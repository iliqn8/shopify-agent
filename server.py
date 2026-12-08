from flask import Flask, request, jsonify, render_template, send_from_directory, Response, stream_with_context
from dotenv import load_dotenv
import os
import json
import subprocess
import socket
import threading
import requests as _req

load_dotenv()

import knowledge_base as kb
import claude_agent as agent
import dev_agent
import theme_writer

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "generated_images"), exist_ok=True)

kb.init_db()

import contextvars
import shopify_client as _sc


@app.before_request
def _pick_store():
    # Each browser says which store it works on (X-Store header, or ?store= for
    # links/EventSource). Everything in this request - and every background job
    # it starts through _spawn - talks to that store.
    _sc.use_store(request.headers.get("X-Store") or request.args.get("store"))


def _spawn(fn):
    """Start a daemon thread that keeps the request's store (contextvars)."""
    ctx = contextvars.copy_context()
    threading.Thread(target=lambda: ctx.run(fn), daemon=True).start()

# ── Start image generator in background thread ─────────────────────────────

def _start_imagegen():
    try:
        from imagegen_server import run_imagegen
        run_imagegen(port=5001)
    except Exception as e:
        print(f"[imagegen] Failed to start: {e}")

threading.Thread(target=_start_imagegen, daemon=True).start()


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("app.html")


# ── Stores ─────────────────────────────────────────────────────────────────

@app.route("/api/stores", methods=["GET"])
def stores_list():
    return jsonify({"stores": _sc.public_stores(), "current": _sc.current_store()})


@app.route("/api/stores", methods=["POST"])
def stores_add():
    d = request.json or {}
    try:
        s = _sc.add_store(d.get("domain", ""), name=d.get("name", ""), token=d.get("token", ""),
                          client_id=d.get("client_id", ""), client_secret=d.get("client_secret", ""))
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "store": s})


@app.route("/api/stores/<path:domain>", methods=["DELETE"])
def stores_remove(domain):
    if not any(s["domain"] == domain and s["removable"] for s in _sc.public_stores()):
        return jsonify({"error": "This store is set in Railway variables and can't be removed here"}), 400
    _sc.remove_store(domain)
    return jsonify({"ok": True})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    kb.save_message("user", user_message)
    history = kb.get_history(limit=20)
    context = kb.get_context_for_message(user_message)
    messages = [{"role": m["role"], "content": m["content"]} for m in history]

    try:
        reply, _ = agent.chat(messages, extra_context=context)
    except Exception as e:
        reply = f"Error: {str(e)}"

    kb.save_message("assistant", reply)
    return jsonify({"reply": reply})


# ── Streaming chat with live status updates ────────────────────────────────

_chat_jobs = {}  # job_id -> {"events": [], "done": False}


@app.route("/api/chat-start", methods=["POST"])
def chat_start():
    import base64 as _b64, uuid as _uuid2
    data = request.json
    user_message = data.get("message", "").strip()

    # Support both single image (legacy) and multiple images array
    images_raw = data.get("images") or []
    if not images_raw and data.get("image_b64"):
        images_raw = [{"b64": data["image_b64"], "filename": data.get("image_filename", "image.jpg")}]

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    kb.save_message("user", user_message)
    history = kb.get_history(limit=20)
    context = kb.get_context_for_message(user_message)

    MEDIA_TYPES = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                   "png": "image/png", "gif": "image/gif", "webp": "image/webp"}

    # Build messages list; inject images if provided
    messages = []
    for m in history[:-1]:
        messages.append({"role": m["role"], "content": m["content"]})

    if images_raw:
        content = []
        for img in images_raw:
            ext = img["filename"].rsplit(".", 1)[-1].lower()
            media_type = MEDIA_TYPES.get(ext, "image/jpeg")
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img["b64"]}})
        content.append({"type": "text", "text": user_message})
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": user_message})

    # Inject training images for matching categories (max 3, before user images)
    training_imgs = kb.get_images_for_message(user_message)
    if training_imgs:
        last = messages[-1]
        if isinstance(last.get("content"), str):
            base_content = [{"type": "text", "text": last["content"]}]
        else:
            base_content = list(last.get("content", []))
        extra = []
        for img in training_imgs[:3]:
            extra.append({"type": "image", "source": {
                "type": "base64", "media_type": img["media_type"], "data": img["b64"]
            }})
        if extra:
            extra.append({"type": "text", "text": "[Reference images from training — use as visual guide]"})
            messages[-1] = {**last, "content": extra + base_content}

    # Save each attached image and pass URLs to agent context
    if images_raw:
        port = os.getenv("PORT", "5001")
        attach_urls = []
        for img in images_raw:
            ext = img["filename"].rsplit(".", 1)[-1].lower() or "jpg"
            saved_filename = f"user_attach_{_uuid2.uuid4().hex[:8]}.{ext}"
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)
            with open(saved_path, "wb") as _f:
                _f.write(_b64.b64decode(img["b64"]))
            attach_urls.append(f"http://127.0.0.1:{port}/user-uploads/{saved_filename}")
        urls_str = ", ".join(attach_urls)
        context = (context or "") + f"\n\n[USER ATTACHED {len(attach_urls)} IMAGE(S) — use these URLs with upload_images_to_product: {urls_str}]"

    import uuid
    job_id = str(uuid.uuid4())
    _chat_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            for event in agent.chat_stream(messages, extra_context=context):
                _chat_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    reply = event.get("reply", "")
                    kb.save_message("assistant", reply)
                    _chat_jobs[job_id]["done"] = True
        except Exception as e:
            err = f"Error: {e}"
            kb.save_message("assistant", err)
            _chat_jobs[job_id]["events"].append({"type": "done", "reply": err, "messages": []})
            _chat_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})


@app.route("/api/chat-poll/<job_id>")
def chat_poll(job_id):
    job = _chat_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    since = request.args.get("since", 0, type=int)
    events = job["events"][since:]
    done = job["done"]
    # Clean up finished jobs after a delay
    if done and since + len(events) >= len(job["events"]):
        threading.Timer(60, lambda: _chat_jobs.pop(job_id, None)).start()
    return jsonify({"events": events, "total": len(job["events"]), "done": done})


@app.route("/api/history", methods=["GET"])
def history():
    return jsonify(kb.get_history(limit=100))


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    kb.clear_history()
    return jsonify({"ok": True})


@app.route("/api/knowledge", methods=["GET"])
def list_knowledge():
    return jsonify(kb.list_knowledge())


_IMAGE_EXTS = {"png", "jpg", "jpeg", "gif", "webp"}


def _read_uploaded_file(f):
    filename = f.filename.lower()
    if filename.endswith(".docx"):
        try:
            import docx, io
            doc = docx.Document(io.BytesIO(f.read()))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            return f"[Could not parse docx: {e}]"
    return f.read().decode("utf-8", errors="ignore")


@app.route("/api/knowledge", methods=["POST"])
def add_knowledge():
    import uuid as _uuid3
    category = request.args.get("category", "General")
    if "file" in request.files:
        f = request.files["file"]
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext in _IMAGE_EXTS:
            # Save image to persistent storage
            os.makedirs(kb.IMAGES_DIR, exist_ok=True)
            filename = f"training_{_uuid3.uuid4().hex[:8]}.{ext}"
            save_path = os.path.join(kb.IMAGES_DIR, filename)
            f.save(save_path)
            kb.add_image(f.filename, save_path, category)
            return jsonify({"ok": True, "name": f.filename, "type": "image"})
        content = _read_uploaded_file(f)
        kb.add_knowledge(f.filename, content, category)
        return jsonify({"ok": True, "name": f.filename})
    data = request.json or {}
    name = data.get("name", "Manual")
    content = data.get("content", "")
    category = data.get("category", category)
    if not content:
        return jsonify({"error": "No content"}), 400
    kb.add_knowledge(name, content, category)
    return jsonify({"ok": True})


@app.route("/api/categories", methods=["GET"])
def get_categories():
    return jsonify(kb.list_categories())


@app.route("/api/knowledge/<int:kid>", methods=["DELETE"])
def delete_knowledge(kid):
    kb.delete_knowledge(kid)
    return jsonify({"ok": True})


import time as _time
_START_TIME = str(int(_time.time()))

@app.route("/api/version")
def version():
    v = os.getenv("RAILWAY_GIT_COMMIT_SHA", _START_TIME)
    return jsonify({"version": v})


@app.route("/api/network-info")
def network_info():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "127.0.0.1"
    port = os.getenv("PORT", "5001")
    return jsonify({"local_ip": local_ip, "port": port, "url": f"http://{local_ip}:{port}"})


@app.route("/api/start-imagegen", methods=["POST"])
def start_imagegen():
    return jsonify({"status": "running"})


_dev_jobs = {}  # job_id -> {"events": [], "done": False}


@app.route("/api/dev-chat", methods=["POST"])
def dev_chat():
    data = request.json
    messages = data.get("messages", [])
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400
    image_b64 = data.get("image_b64")
    image_filename = data.get("image_filename", "image.jpg")
    if image_b64:
        import re as _re
        ext = image_filename.rsplit(".", 1)[-1].lower() if "." in image_filename else "jpeg"
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/jpeg")
        messages.append({"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": image_b64}},
            {"type": "text", "text": user_message},
        ]})
    else:
        messages.append({"role": "user", "content": user_message})

    import uuid, threading as _th
    job_id = str(uuid.uuid4())
    _dev_jobs[job_id] = {"events": [{"type": "status", "text": "🤔 Thinking..."}], "done": False}

    def run():
        try:
            for event in dev_agent.chat_stream(messages):
                if event.get("type") != "ping":
                    _dev_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _dev_jobs[job_id]["done"] = True
        except Exception as e:
            _dev_jobs[job_id]["events"].append({"type": "done", "reply": f"Error: {e}", "messages": messages})
            _dev_jobs[job_id]["done"] = True

    _th.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/dev-poll/<job_id>")
def dev_poll(job_id):
    job = _dev_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    since = request.args.get("since", 0, type=int)
    events = job["events"][since:]
    if job["done"] and not _dev_jobs.get(job_id + "_keep"):
        # Clean up after done is fully consumed
        if since + len(events) >= len(job["events"]):
            threading.Timer(30, lambda: _dev_jobs.pop(job_id, None)).start()
    return jsonify({"events": events, "total": len(job["events"]), "done": job["done"]})


_build_jobs = {}


@app.route("/api/product-build-start", methods=["POST"])
def product_build_start():
    import uuid as _uuid4
    data = request.json or {}
    product_name = data.get("product_name", "").strip()
    competitor_url = data.get("competitor_url", "").strip()
    product_cost = data.get("product_cost", "0")
    shipping_cost = data.get("shipping_cost", "0")
    images = data.get("images", [])

    if not product_name:
        return jsonify({"error": "Product name required"}), 400

    job_id = str(_uuid4.uuid4())
    _build_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            import product_builder
            for event in product_builder.build_stream(
                product_name, competitor_url, product_cost, shipping_cost, images,
                prompt_override=data.get("prompt", ""),
                angle=(data.get("angle") or "").strip()
            ):
                _build_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _build_jobs[job_id]["done"] = True
        except Exception as e:
            _build_jobs[job_id]["events"].append({"type": "done", "reply": f"Error: {e}"})
            _build_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})


@app.route("/api/palettes-more-start", methods=["POST"])
def palettes_more_start():
    """Re-roll just the colours, for when the offered palettes are not it.

    Shares _build_jobs and /api/product-build-poll with the full build, so the
    front end polls it the same way.
    """
    import uuid as _uuid5, re as _re
    data = request.json or {}
    product_name = (data.get("product_name") or "").strip()
    if not product_name:
        return jsonify({"error": "Product name required"}), 400

    base_color = (data.get("base_color") or "").strip()
    if base_color:
        if not _re.fullmatch(r"#[0-9A-Fa-f]{6}", base_color):
            return jsonify({"error": "Base colour must be a hex like #1F4D3A."}), 400
        base_color = base_color.upper()

    # What is on screen already, so the re-roll moves away from it and does not
    # reuse its letters. Parsed from the text rather than trusted from the client.
    existing = {}
    text = data.get("text") or ""
    if text:
        try:
            import palette as _pal
            existing = {k: v for k, v in _pal.parse_palettes(text).items() if k}
        except Exception:
            existing = {}

    job_id = str(_uuid5.uuid4())
    _build_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            import product_builder
            for event in product_builder.more_palettes(
                product_name,
                (data.get("competitor_url") or "").strip(),
                data.get("product_cost", "0"),
                data.get("shipping_cost", "0"),
                images=data.get("images", []),
                prompt_override=data.get("prompt", ""),
                base_color=base_color or None,
                angle=(data.get("angle") or "").strip(),
                existing=existing,
                taken_letters=list(existing.keys()),
            ):
                _build_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _build_jobs[job_id]["done"] = True
        except Exception as e:
            _build_jobs[job_id]["events"].append({"type": "done", "reply": f"Error: {e}"})
            _build_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})



@app.route("/api/product-publish", methods=["POST"])
def product_publish():
    import product_publisher as pub
    data = request.json or {}
    product_name = data.get("product_name", "").strip()
    generated_text = data.get("generated_text", "").strip()
    if not product_name or not generated_text:
        return jsonify({"error": "Missing fields"}), 400
    try:
        try:
            result = pub.publish(product_name, generated_text,
                                 base_template=data.get("base_template"))
        except pub.ParseProblem as bad:
            # Nothing was created. Say what is wrong with the output rather
            # than publishing a page that has to be repaired by hand.
            return jsonify({"error": "The generated output did not parse cleanly.",
                            "problems": bad.problems}), 400
        kb.save_product_page(
            product_name=product_name,
            generated_text=generated_text,
            title=result.get("title"),
            price=result.get("price"),
            shopify_product_id=result.get("product_id"),
            shopify_product_url=result.get("product_url"),
            admin_url=result.get("admin_url"),
            template_suffix=result.get("template_suffix"),
        )
        return jsonify({"ok": True, **result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/product-pages", methods=["GET"])
def list_product_pages():
    return jsonify(kb.list_product_pages())


# ── Writing generated copy and colours into the theme ──────────────────────

def _theme_request():
    """The bits every theme-writing call needs, read the same way each time."""
    d = request.json or {}
    return {
        "text": (d.get("text") or "").strip(),
        "template_key": (d.get("template") or "").strip() or theme_writer.TEMPLATE_KEY,
        "do_colors": bool(d.get("colors", True)),
        "do_copy": bool(d.get("copy", True)),
        "do_globals": bool(d.get("globals", False)),
        "palette_choice": (d.get("palette") or "").strip(),
    }


@app.route("/api/theme-templates", methods=["GET"])
def theme_templates():
    try:
        return jsonify(theme_writer.list_product_templates())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/theme-format-help", methods=["GET"])
def theme_format_help():
    return jsonify({"blocks": theme_writer.FORMAT_HELP,
                    "rules": theme_writer.FORMAT_RULES})


@app.route("/api/theme-preview", methods=["POST"])
def theme_preview():
    args = _theme_request()
    if not args["text"]:
        return jsonify({"error": "Paste the generated output first."}), 400
    try:
        result = theme_writer.build(**args)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    # the new file bodies are rebuilt on apply; sending them twice is wasted weight
    result.pop("files", None)
    return jsonify(result)


@app.route("/api/theme-apply", methods=["POST"])
def theme_apply():
    args = _theme_request()
    if not args["text"]:
        return jsonify({"error": "Paste the generated output first."}), 400
    try:
        result = theme_writer.build(**args)
        outcome = theme_writer.apply(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    if not outcome.get("ok"):
        return jsonify({"error": outcome.get("error"),
                        "problems": outcome.get("problems", [])}), 400
    return jsonify({**outcome, "changed": len(result["changes"])})


@app.route("/api/builder-prompts", methods=["GET", "POST"])
def builder_prompts():
    """Saved Product Builder prompts. Same table as Clip Studio, own kind."""
    if request.method == "GET":
        return jsonify(kb.list_prompts("builder"))
    d = request.json or {}
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Nothing to save."}), 400
    title = (d.get("title") or "").strip() or (prompt[:40] + ("…" if len(prompt) > 40 else ""))
    return jsonify({"id": kb.save_prompt(title, prompt, "builder"), "title": title})


@app.route("/api/builder-prompts/<int:pid>", methods=["DELETE"])
def delete_builder_prompt(pid):
    kb.delete_prompt(pid)
    return jsonify({"ok": True})


@app.route("/api/product-pages/<int:pid>", methods=["DELETE"])
def delete_product_page(pid):
    kb.delete_product_page(pid)
    return jsonify({"ok": True})


@app.route("/api/backup-db")
def backup_db():
    from flask import send_file
    db_path = kb.DB_PATH
    if not os.path.exists(db_path):
        return jsonify({"error": "DB not found"}), 404
    return send_file(db_path, as_attachment=True, download_name="knowledge_backup.db")


@app.route("/api/restore-db", methods=["POST"])
def restore_db():
    import shutil
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    backup_path = kb.DB_PATH + ".bak"
    shutil.copy2(kb.DB_PATH, backup_path)
    f.save(kb.DB_PATH)
    kb.init_db()
    return jsonify({"ok": True})


@app.route("/api/product-build-poll/<job_id>")
def product_build_poll(job_id):
    job = _build_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    since = request.args.get("since", 0, type=int)
    events = job["events"][since:]
    done = job["done"]
    if done and since + len(events) >= len(job["events"]):
        threading.Timer(120, lambda: _build_jobs.pop(job_id, None)).start()
    return jsonify({"events": events, "total": len(job["events"]), "done": done})


_section_jobs = {}


@app.route("/api/section-video-frames", methods=["POST"])
def section_video_frames():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    import section_builder
    frames = section_builder.extract_video_frames(f.read())
    if not frames:
        return jsonify({"error": "Could not read frames from this video"}), 400
    return jsonify({"frames": frames})


@app.route("/api/section-auto-capture", methods=["POST"])
def section_auto_capture():
    import uuid as _uuid_cap
    data = request.json or {}
    url = data.get("url", "").strip()
    section_hint = data.get("section_hint", "").strip() or None
    template_image = data.get("template_image")
    template_b64 = template_image.get("b64") if template_image else None
    if not url:
        return jsonify({"error": "URL required"}), 400

    job_id = str(_uuid_cap.uuid4())
    _section_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            import browser_capture
            _section_jobs[job_id]["events"].append({"type": "status", "text": "🌐 Opening browser..."})
            result = browser_capture.capture_page(url, section_hint, template_b64)
            if result.get("error"):
                _section_jobs[job_id]["events"].append({
                    "type": "done",
                    "error": result["error"],
                })
            else:
                _section_jobs[job_id]["events"].append({
                    "type": "done",
                    "screenshot_desktop_b64": result.get("screenshot_desktop_b64"),
                    "screenshot_mobile_b64": result.get("screenshot_mobile_b64"),
                    "page_context": result.get("computed_styles"),
                    "section_matched": result.get("section_matched", False),
                    "matched_text": result.get("matched_text"),
                })
            _section_jobs[job_id]["done"] = True
        except Exception as e:
            _section_jobs[job_id]["events"].append({"type": "done", "error": str(e)})
            _section_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})


@app.route("/api/section-build-start", methods=["POST"])
def section_build_start():
    import uuid as _uuid5
    data = request.json or {}
    reference_url = data.get("reference_url", "").strip()
    section_name = data.get("section_name", "").strip() or None
    notes = data.get("notes", "").strip() or None
    image_desktop = data.get("image_desktop")
    image_mobile = data.get("image_mobile")
    video_frames = data.get("video_frames") or None
    page_context = data.get("page_context") or None

    if not reference_url:
        return jsonify({"error": "Reference URL required"}), 400
    if not image_desktop or not image_desktop.get("b64"):
        return jsonify({"error": "Desktop screenshot required"}), 400

    job_id = str(_uuid5.uuid4())
    _section_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            import section_builder
            for event in section_builder.build_stream(
                reference_url, image_desktop, image_mobile, section_name, notes, video_frames,
                page_context
            ):
                _section_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _section_jobs[job_id]["done"] = True
        except Exception as e:
            _section_jobs[job_id]["events"].append({"type": "done", "reply": f"Error: {e}"})
            _section_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})


@app.route("/api/section-build-poll/<job_id>")
def section_build_poll(job_id):
    job = _section_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    since = request.args.get("since", 0, type=int)
    events = job["events"][since:]
    done = job["done"]
    if done and since + len(events) >= len(job["events"]):
        threading.Timer(120, lambda: _section_jobs.pop(job_id, None)).start()
    return jsonify({"events": events, "total": len(job["events"]), "done": done})


@app.route("/api/section-edit-start", methods=["POST"])
def section_edit_start():
    import uuid as _uuid6
    data = request.json or {}
    current_code = data.get("current_code", "").strip()
    edit_instructions = data.get("edit_instructions", "").strip()
    reference_url = data.get("reference_url", "").strip() or None
    section_name = data.get("section_name", "").strip() or None
    image_desktop = data.get("image_desktop")
    image_mobile = data.get("image_mobile")
    video_frames = data.get("video_frames") or None
    extra_images = data.get("extra_images") or None
    page_context = data.get("page_context") or None

    if not current_code:
        return jsonify({"error": "No existing code to edit"}), 400
    if not edit_instructions:
        return jsonify({"error": "Describe what to change"}), 400

    job_id = str(_uuid6.uuid4())
    _section_jobs[job_id] = {"events": [], "done": False}

    def run():
        try:
            import section_builder
            for event in section_builder.edit_stream(
                current_code, edit_instructions, reference_url, image_desktop, image_mobile,
                video_frames, extra_images, section_name, page_context
            ):
                _section_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _section_jobs[job_id]["done"] = True
        except Exception as e:
            _section_jobs[job_id]["events"].append({"type": "done", "reply": f"Error: {e}"})
            _section_jobs[job_id]["done"] = True

    _spawn(run)
    return jsonify({"job_id": job_id})


@app.route("/api/section-publish", methods=["POST"])
def section_publish():
    import section_builder
    import shopify_client as sc
    data = request.json or {}
    section_name = data.get("section_name", "").strip() or "Custom Section"
    liquid_code = data.get("liquid_code", "").strip()
    reference_url = data.get("reference_url", "").strip()

    if not liquid_code:
        return jsonify({"error": "Missing liquid_code"}), 400

    try:
        theme = sc.get_active_theme()
        if not theme:
            return jsonify({"error": "No active theme found"}), 500
        theme_id = theme["id"]
        asset_key = section_builder.unique_asset_key(section_name)
        sc.update_theme_file(theme_id, asset_key, liquid_code)
        kb.save_custom_section(
            section_name=section_name,
            asset_key=asset_key,
            liquid_code=liquid_code,
            reference_url=reference_url,
            theme_id=str(theme_id),
            shop=sc.SHOP,
        )
        return jsonify({
            "ok": True,
            "asset_key": asset_key,
            "theme_id": theme_id,
            "editor_url": f"https://{sc.SHOP}/admin/themes/{theme_id}/editor",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/custom-sections", methods=["GET"])
def list_custom_sections():
    return jsonify(kb.list_custom_sections())


@app.route("/api/custom-sections/<int:sid>", methods=["DELETE"])
def delete_custom_section(sid):
    import shopify_client as sc
    row = kb.get_custom_section(sid)
    if row and row.get("shop"):
        sc.use_store(row["shop"])
    if row and row.get("theme_id") and row.get("asset_key"):
        try:
            sc.delete_theme_file(row["theme_id"], row["asset_key"])
        except Exception as e:
            print(f"[section_builder] Failed to delete theme file: {e}")
    kb.delete_custom_section(sid)
    return jsonify({"ok": True})


@app.route("/api/custom-sections/<int:sid>/republish", methods=["POST"])
def republish_custom_section(sid):
    import shopify_client as sc
    data = request.json or {}
    liquid_code = data.get("liquid_code", "").strip()
    if not liquid_code:
        return jsonify({"error": "Missing liquid_code"}), 400

    row = kb.get_custom_section(sid)
    if not row:
        return jsonify({"error": "Section not found"}), 404
    if row.get("shop"):
        sc.use_store(row["shop"])

    try:
        sc.update_theme_file(row["theme_id"], row["asset_key"], liquid_code)
        kb.update_custom_section_code(sid, liquid_code)
        return jsonify({"ok": True, "asset_key": row["asset_key"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Video Cloner ───────────────────────────────────────────────────────────

_video_jobs = {}


def _run_video_job(job_id, generator_factory):
    """Drain a video_cloner generator into a pollable job."""
    def run():
        try:
            for event in generator_factory():
                _video_jobs[job_id]["events"].append(event)
                if event.get("type") == "done":
                    _video_jobs[job_id]["done"] = True
        except Exception as e:
            _video_jobs[job_id]["events"].append({"type": "done", "error": f"{type(e).__name__}: {e}"})
            _video_jobs[job_id]["done"] = True

    _video_jobs[job_id] = {"events": [], "done": False}
    _spawn(run)


@app.route("/api/video-models")
def video_models():
    import fal_client
    import avatar_registry
    ok, msg = fal_client.check_account()
    return jsonify({
        "video_models": [{"key": k, **v} for k, v in fal_client.VIDEO_MODELS.items()],
        "avatar_models": [{"key": k, **v} for k, v in avatar_registry.AVATAR_MODELS.items()],
        "default_avatar_model": avatar_registry.DEFAULT_AVATAR_MODEL,
        "providers": avatar_registry.providers_status(),
        "voices": fal_client.AVATAR_VOICES,
        "account_ok": ok,
        "account_message": msg,
    })


@app.route("/api/video-preflight")
def video_preflight():
    """Check the ffmpeg assembly path without generating anything."""
    import video_assembler
    ok, msg = video_assembler.preflight(burn_subtitles=True)
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/video-voices/<model_key>")
def video_voices(model_key):
    import avatar_registry
    try:
        return jsonify({"voices": avatar_registry.list_voices(model_key)})
    except avatar_registry.AvatarError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e), "voices": []})


@app.route("/api/video-analyze-start", methods=["POST"])
def video_analyze_start():
    import uuid as _uuid_v
    import video_cloner

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No video uploaded"}), 400
    video_bytes = f.read()
    if not video_bytes:
        return jsonify({"error": "Empty video file"}), 400

    product = None
    raw_product = request.form.get("product")
    if raw_product:
        try:
            product = json.loads(raw_product)
        except ValueError:
            product = None
    notes = (request.form.get("notes") or "").strip() or None
    mode = request.form.get("mode") or "recreate"
    if mode not in ("recreate", "same_product", "my_product"):
        mode = "recreate"

    target_duration = None
    raw_target = (request.form.get("target_duration") or "").strip()
    if raw_target:
        try:
            target_duration = max(2.0, min(180.0, float(raw_target)))
        except ValueError:
            target_duration = None

    import base64 as _b64

    def _read_images(field):
        out = []
        for f in request.files.getlist(field):
            raw = f.read()
            if raw:
                out.append({"b64": _b64.b64encode(raw).decode(),
                            "media_type": f.content_type or "image/jpeg"})
        return out

    product_images = _read_images("product_images")
    subject_images = _read_images("subject_images")
    environment_images = _read_images("environment_images")

    if mode == "my_product" and not product_images and not (product or {}).get("image"):
        return jsonify({"error": "Pick a Shopify product that has a photo, or upload photos of "
                                 "your product — without one the product would be invented."}), 400

    job_id = str(_uuid_v.uuid4())
    _run_video_job(job_id, lambda: video_cloner.analyze_stream(
        video_bytes, product, notes, mode, product_images, target_duration,
        subject_images, environment_images))
    return jsonify({"job_id": job_id})


@app.route("/api/video-rewrite-start", methods=["POST"])
def video_rewrite_start():
    import uuid as _uuid_v2
    import video_cloner

    data = request.json or {}
    recipe = data.get("recipe")
    instructions = (data.get("instructions") or "").strip()
    if not recipe:
        return jsonify({"error": "Missing recipe"}), 400
    if not instructions:
        return jsonify({"error": "Missing instructions"}), 400

    job_id = str(_uuid_v2.uuid4())
    _run_video_job(job_id, lambda: video_cloner.rewrite_stream(recipe, instructions))
    return jsonify({"job_id": job_id})


@app.route("/api/video-generate-start", methods=["POST"])
def video_generate_start():
    import uuid as _uuid_v3
    import video_cloner

    data = request.json or {}
    recipe = data.get("recipe")
    if not recipe:
        return jsonify({"error": "Missing recipe"}), 400

    import avatar_registry
    video_model = data.get("video_model") or video_cloner.DEFAULT_VIDEO_MODEL
    avatar_model = data.get("avatar_model") or avatar_registry.DEFAULT_AVATAR_MODEL
    avatar_image_url = data.get("avatar_image_url") or None
    avatar_voice = data.get("avatar_voice") or None
    product_image_url = data.get("product_image_url") or None
    product_name = data.get("product_name") or None
    burn_subtitles = data.get("burn_subtitles", False)
    narration = data.get("narration") or "auto"
    if narration not in ("auto", "on", "off"):
        narration = "auto"
    ambient = data.get("ambient", True)

    project_id = kb.save_video_project(
        title=recipe.get("title", "Untitled video"),
        recipe_json=json.dumps(recipe),
        product_name=product_name,
        video_model=video_model,
        status="generating",
    )

    job_id = str(_uuid_v3.uuid4())

    def factory():
        for event in video_cloner.generate_stream(
            recipe,
            video_model=video_model,
            avatar_model=avatar_model,
            avatar_image_url=avatar_image_url,
            avatar_voice=avatar_voice,
            product_image_url=product_image_url,
            burn_subtitles=burn_subtitles,
            narration=narration,
            narrator_voice=(data.get("narrator_voice") or None),
            ambient=ambient,
        ):
            if event.get("type") == "done":
                fields = {}
                # Clips may be present even on failure (assembly died after the
                # scenes were paid for) — persist them so a retry is free.
                if event.get("clips"):
                    fields["clips_json"] = json.dumps({
                        "clips": event["clips"],
                        "global_audio_url": event.get("global_audio_url"),
                        "ambient_audio_url": event.get("ambient_audio_url"),
                    })
                    fields["scene_urls"] = json.dumps([c["url"] for c in event["clips"]])
                if event.get("error"):
                    fields["status"] = "failed"
                else:
                    fields["status"] = "done"
                    fields["filename"] = event.get("filename")
                kb.update_video_project(project_id, **fields)
                event["project_id"] = project_id
                event["can_reassemble"] = bool(event.get("clips"))
                event.pop("clips", None)   # keep the poll payload small
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id, "project_id": project_id})


@app.route("/api/video-reassemble/<int:pid>", methods=["POST"])
def video_reassemble(pid):
    """Rebuild the final MP4 from clips already generated for this project."""
    import uuid as _uuid_v4
    import video_cloner

    row = kb.get_video_project(pid)
    if not row:
        return jsonify({"error": "Project not found"}), 404

    try:
        stored = json.loads(row.get("clips_json") or "[]")
    except ValueError:
        stored = []
    # Older projects stored a bare list, before narration moved to one track.
    if isinstance(stored, dict):
        clips = stored.get("clips") or []
        global_audio_url = stored.get("global_audio_url")
        ambient_audio_url = stored.get("ambient_audio_url")
    else:
        clips, global_audio_url, ambient_audio_url = stored, None, None
    if not clips:
        return jsonify({"error": "This project has no saved clips — it predates "
                                 "clip retention, or generation failed before any "
                                 "scene finished."}), 400

    try:
        recipe = json.loads(row.get("recipe_json") or "{}")
    except ValueError:
        recipe = {}

    data = request.json or {}
    burn_subtitles = data.get("burn_subtitles", False)
    job_id = str(_uuid_v4.uuid4())

    def factory():
        for event in video_cloner.reassemble_stream(
            clips,
            aspect_ratio=recipe.get("aspect_ratio", "9:16"),
            burn_subtitles=burn_subtitles,
            global_audio_url=global_audio_url,
            ambient_audio_url=ambient_audio_url,
        ):
            if event.get("type") == "done":
                if event.get("error"):
                    kb.update_video_project(pid, status="failed")
                else:
                    kb.update_video_project(pid, status="done",
                                            filename=event.get("filename"))
                event["project_id"] = pid
                event.pop("clips", None)
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id, "project_id": pid})


@app.route("/api/video-revise/<int:pid>", methods=["POST"])
def video_revise(pid):
    """Fix specific things in an already-generated video.

    Only the scenes the request actually touches are animated again; every
    other scene reuses the clip it already has, so a note about one moment
    costs one video call instead of the whole video.
    """
    import uuid as _uuid_v5
    import video_cloner

    data = request.json or {}
    instructions = (data.get("instructions") or "").strip()
    if not instructions:
        return jsonify({"error": "Say what should be changed."}), 400

    row = kb.get_video_project(pid)
    if not row:
        return jsonify({"error": "Project not found"}), 404

    try:
        stored = json.loads(row.get("clips_json") or "[]")
    except ValueError:
        stored = []
    clips = stored.get("clips") if isinstance(stored, dict) else stored
    if not clips:
        return jsonify({"error": "This project has no saved scenes, so there is "
                                 "nothing to revise — it would have to be generated "
                                 "again from the recipe."}), 400

    try:
        recipe = json.loads(row.get("recipe_json") or "{}")
    except ValueError:
        recipe = {}

    job_id = str(_uuid_v5.uuid4())

    def factory():
        for event in video_cloner.revise_stream(
            recipe, clips, instructions,
            video_model=row.get("video_model") or video_cloner.DEFAULT_VIDEO_MODEL,
            burn_subtitles=data.get("burn_subtitles", False),
            narration=data.get("narration") or "auto",
            narrator_voice=data.get("narrator_voice") or None,
            ambient=data.get("ambient", True),
        ):
            if event.get("type") == "done":
                fields = {}
                if event.get("clips"):
                    fields["clips_json"] = json.dumps({
                        "clips": event["clips"],
                        "global_audio_url": event.get("global_audio_url"),
                        "ambient_audio_url": event.get("ambient_audio_url"),
                    })
                    fields["scene_urls"] = json.dumps([c["url"] for c in event["clips"]])
                if event.get("recipe"):
                    # Durations and prompts moved; the stored recipe has to
                    # follow or a later revision would plan against stale text.
                    fields["recipe_json"] = json.dumps(event["recipe"])
                if event.get("error"):
                    fields["status"] = "failed"
                else:
                    fields["status"] = "done"
                    fields["filename"] = event.get("filename")
                kb.update_video_project(pid, **fields)
                event["project_id"] = pid
                event.pop("clips", None)
                event.pop("recipe", None)
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id, "project_id": pid})


@app.route("/api/video-poll/<job_id>")
def video_poll(job_id):
    job = _video_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    since = request.args.get("since", 0, type=int)
    events = job["events"][since:]
    done = job["done"]
    if done and since + len(events) >= len(job["events"]):
        threading.Timer(120, lambda: _video_jobs.pop(job_id, None)).start()
    return jsonify({"events": events, "total": len(job["events"]), "done": done})


@app.route("/api/video-estimate", methods=["POST"])
def video_estimate():
    import video_cloner
    data = request.json or {}
    import avatar_registry
    recipe = data.get("recipe") or {}
    model = data.get("video_model") or video_cloner.DEFAULT_VIDEO_MODEL
    avatar_model = data.get("avatar_model") or avatar_registry.DEFAULT_AVATAR_MODEL
    return jsonify(video_cloner.estimate_cost(recipe, model, avatar_model))


@app.route("/api/video-upload-image", methods=["POST"])
def video_upload_image():
    """Turn an uploaded actor photo into a reference the chosen provider accepts.

    fal wants a URL; HeyGen wants a talking_photo_id it minted itself — the
    registry hides that difference.
    """
    import avatar_registry
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    model_key = request.form.get("avatar_model") or avatar_registry.DEFAULT_AVATAR_MODEL
    try:
        ref = avatar_registry.upload_actor(
            model_key, f.read(), f.filename or "actor.jpg", f.content_type)
        return jsonify({"url": ref})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/video-projects", methods=["GET"])
def list_video_projects():
    rows = kb.list_video_projects()
    for r in rows:
        # The clip blob is only needed server-side; the list just needs to know
        # whether a free retry is possible.
        r["can_reassemble"] = bool(r.pop("clips_json", None))
        r.pop("recipe_json", None)
    return jsonify(rows)


@app.route("/api/video-projects/<int:pid>", methods=["DELETE"])
def delete_video_project(pid):
    kb.delete_video_project(pid)
    return jsonify({"ok": True})


# ── Clip Studio ────────────────────────────────────────────────────────────
# Reuses _video_jobs and /api/video-poll: the event shape is identical and the
# front end already has one poller for it.

@app.route("/api/clip-options")
def clip_options():
    import clip_studio
    import fal_client
    ok, msg = fal_client.check_account()
    return jsonify({**clip_studio.options(), "account_ok": ok, "account_message": msg})


@app.route("/api/clip-estimate", methods=["POST"])
def clip_estimate():
    import clip_studio
    d = request.json or {}
    model = d.get("model") or clip_studio.DEFAULT_MODEL
    seconds = clip_studio.clamp_seconds(
        d.get("seconds") or clip_studio.MIN_SECONDS, model)
    return jsonify({
        # The clamped length is returned too: the model may not sell what was
        # asked for, and the quote has to be for the clip that would be made.
        "seconds": seconds,
        "usd": clip_studio.estimate_cost(
            seconds, d.get("resolution"), d.get("aspect") or "16:9",
            model, bool(d.get("audio", True))),
    })


@app.route("/api/clip-reference", methods=["POST"])
def clip_reference():
    """Take an upload or a pasted URL and return a fal URL cropped to the ratio.

    Cropping happens here rather than at generation time so the user sees the
    frame the model will actually start from, in the shape they picked.
    """
    import clip_studio
    aspect = request.form.get("aspect") or (request.json or {}).get("aspect") or "16:9"
    try:
        f = request.files.get("file")
        if f:
            raw = f.read()
        else:
            url = (request.form.get("url") or (request.json or {}).get("url") or "").strip()
            if not url:
                return jsonify({"error": "Upload an image or paste an image URL."}), 400
            raw = clip_studio.fetch_reference(url)
        # mode=ref: one of several @Image references, kept uncropped.
        mode = request.form.get("mode") or (request.get_json(silent=True) or {}).get("mode")
        if mode == "ref":
            return jsonify({"url": clip_studio.prepare_free_reference(raw)})
        return jsonify({"url": clip_studio.prepare_reference(raw, aspect)})
    except clip_studio.ClipError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/clip-idea-image", methods=["POST"])
def clip_idea_image():
    """Prepare a photo for the prompt writer to look at.

    Distinct from /api/clip-reference: that one crops and uploads to fal to be
    the clip's first frame, this one just gets bytes into a shape Claude can
    read. A user may well use the same photo for both.
    """
    import clip_studio
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    try:
        return jsonify(clip_studio.prepare_idea_image(f.read()))
    except clip_studio.ClipError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/clip-write-prompt", methods=["POST"])
def clip_write_prompt():
    """Turn an idea (and any photos) into a video prompt, on the shared job queue."""
    import uuid as _uuid_w
    import clip_studio

    d = request.json or {}
    idea = (d.get("idea") or "").strip()
    photos = d.get("photos") or []
    if not idea and not photos and len(d.get("ref_urls") or []) < 2:
        return jsonify({"error": "Describe your idea, or attach a photo."}), 400

    job_id = str(_uuid_w.uuid4())
    _run_video_job(job_id, lambda: clip_studio.write_prompt_stream(
        idea,
        model=d.get("model") or clip_studio.DEFAULT_MODEL,
        seconds=d.get("seconds") or clip_studio.MIN_SECONDS,
        aspect=d.get("aspect") or "16:9",
        has_image=bool(d.get("has_image")),
        photos=photos,
        angle=d.get("angle") or "",
        ref_urls=d.get("ref_urls") or [],
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/clip-angles", methods=["POST"])
def clip_angles():
    """Read a product page and propose marketing angles to choose from."""
    import uuid as _uuid_a
    import clip_studio

    d = request.json or {}
    job_id = str(_uuid_a.uuid4())
    _run_video_job(job_id, lambda: clip_studio.generate_angles_stream(
        url=d.get("url") or "",
        photos=d.get("photos") or [],
        note=d.get("note") or "",
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/clip-refine-prompt", methods=["POST"])
def clip_refine_prompt():
    """Apply a requested change to a prompt that has already been written."""
    import uuid as _uuid_r
    import clip_studio

    d = request.json or {}
    current = (d.get("prompt") or "").strip()
    instructions = (d.get("instructions") or "").strip()
    if not current:
        return jsonify({"error": "There is no prompt to change yet."}), 400
    if not instructions:
        return jsonify({"error": "Say what you would like changed."}), 400

    job_id = str(_uuid_r.uuid4())
    _run_video_job(job_id, lambda: clip_studio.refine_prompt_stream(
        current, instructions,
        model=d.get("model") or clip_studio.DEFAULT_MODEL,
        seconds=d.get("seconds") or clip_studio.MIN_SECONDS,
        aspect=d.get("aspect") or "16:9",
        has_image=bool(d.get("has_image")),
        photos=d.get("photos") or [],
        angle=d.get("angle") or "",
        ref_urls=d.get("ref_urls") or [],
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/clip-generate-start", methods=["POST"])
def clip_generate_start():
    import uuid as _uuid_c
    import json as _json_c
    import clip_studio

    d = request.json or {}
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Write a prompt first."}), 400

    settings = {
        "model": d.get("model") or clip_studio.DEFAULT_MODEL,
        "seconds": d.get("seconds") or clip_studio.MIN_SECONDS,
        "resolution": d.get("resolution"),
        "aspect": d.get("aspect") or "16:9",
        "audio": bool(d.get("audio", True)),
        "container": d.get("container") or "mp4",
        "image_url": d.get("image_url") or None,
        "ref_urls": [u for u in (d.get("ref_urls") or []) if u],
    }

    job_id = str(_uuid_c.uuid4())

    def factory():
        for event in clip_studio.generate_stream(prompt, **settings):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    # Record what was actually made, not what was asked for —
                    # the model may sell a different length than the one typed.
                    kb.save_studio_clip(prompt, _json_c.dumps(dict(
                        {k: event.get(k) for k in
                         ("model", "model_label", "seconds", "resolution",
                          "aspect", "audio", "container", "cost")},
                        provider="fal")),
                        event["filename"])
                except Exception:
                    pass          # a history row is not worth losing the clip over
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/clip-prompts", methods=["GET", "POST"])
def clip_prompts():
    """Saved prompts and saved ideas — same shape, told apart by `kind`."""
    def kind_of(value):
        return "idea" if (value or "").strip() == "idea" else "prompt"

    if request.method == "GET":
        return jsonify(kb.list_prompts(kind_of(request.args.get("kind"))))
    d = request.json or {}
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Nothing to save."}), 400
    title = (d.get("title") or "").strip() or (prompt[:40] + ("…" if len(prompt) > 40 else ""))
    return jsonify({"id": kb.save_prompt(title, prompt, kind_of(d.get("kind"))),
                    "title": title})


@app.route("/api/clip-prompts/<int:pid>", methods=["DELETE"])
def delete_clip_prompt(pid):
    kb.delete_prompt(pid)
    return jsonify({"ok": True})


@app.route("/api/clip-history", methods=["GET"])
def clip_history():
    return jsonify(kb.list_studio_clips("fal"))


@app.route("/api/clip-history/<int:cid>", methods=["DELETE"])
def delete_clip_history(cid):
    kb.delete_studio_clip(cid)
    return jsonify({"ok": True})


# ── Motion Studio (Kling Motion Control on fal) ────────────────────────────
# A person from a photo performs the moves of a reference video. Same job
# queue and poller; history rows live in studio_clips with provider
# "kling-motion" so they never show up in the other two studios.

@app.route("/api/motion-options")
def motion_options():
    import motion_studio
    import fal_client
    ok, msg = fal_client.check_account()
    return jsonify({**motion_studio.options(), "account_ok": ok, "account_message": msg})


@app.route("/api/motion-image", methods=["POST"])
def motion_image():
    import motion_studio
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "Choose an image."}), 400
    try:
        return jsonify(motion_studio.prepare_image(f.read()))
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/motion-clean-image", methods=["POST"])
def motion_clean_image():
    """🧼 Clean photo button in Objects swap — only on request ($0.15, cached)."""
    import motion_studio
    body = request.get_json(silent=True) or {}
    try:
        return jsonify(motion_studio.clean_photo(body.get("url"), body.get("what") or ""))
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/motion-video", methods=["POST"])
def motion_video():
    import motion_studio
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "Choose a video."}), 400
    try:
        return jsonify(motion_studio.prepare_video(f.read(), request.form.get("mode") or "motion"))
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/motion-generate-start", methods=["POST"])
def motion_generate_start():
    import uuid as _uuid_m
    import json as _json_m
    import motion_studio

    d = request.json or {}
    settings = {
        "image_url": d.get("image_url"),
        "video_url": d.get("video_url"),
        "seconds": float(d.get("seconds") or 0),
        "model": d.get("model") or motion_studio.DEFAULT_MODEL,
        "orientation": d.get("orientation") or "video",
        "prompt": (d.get("prompt") or "").strip(),
        "keep_sound": bool(d.get("keep_sound", True)),
        "face_url": d.get("face_url") or None,
        "face_extras": [u for u in (d.get("face_extras") or []) if u],
    }
    if not settings["image_url"] or not settings["video_url"]:
        return jsonify({"error": "Add the reference video and the character photo first."}), 400
    try:
        motion_studio.normalise(settings["model"], settings["orientation"],
                                settings["seconds"], settings["face_url"])
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400

    job_id = str(_uuid_m.uuid4())

    def factory():
        for event in motion_studio.generate_stream(**settings):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    kb.save_studio_clip(settings["prompt"], _json_m.dumps(dict(
                        {k: event.get(k) for k in
                         ("model", "model_label", "seconds", "orientation", "face",
                          "keep_sound", "cost")},
                        provider="kling-motion")),
                        event["filename"])
                except Exception:
                    pass
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/motion-video-from-clip", methods=["POST"])
def motion_video_from_clip():
    """Reuse a finished clip (from this tab's history) as the video to edit."""
    import motion_studio
    import video_assembler
    name = ((request.json or {}).get("filename") or "").replace("\\", "/")
    root = os.path.realpath(video_assembler.OUTPUT_DIR)
    path = os.path.realpath(os.path.join(root, name))
    if not name or not path.startswith(root + os.sep) or not os.path.isfile(path):
        return jsonify({"error": "That clip is no longer on the server."}), 404
    try:
        with open(path, "rb") as fh:
            return jsonify(motion_studio.prepare_video(fh.read(), "swap"))
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/motion-swap-start", methods=["POST"])
def motion_swap_start():
    import uuid as _uuid_s
    import json as _json_s
    import motion_studio

    d = request.json or {}
    settings = {
        "video_file": d.get("video_file"),
        "seconds": float(d.get("seconds") or 0),
        "shots": d.get("shots") or None,
        "swaps": d.get("swaps") or [],
        "extra": (d.get("extra") or "").strip(),
        "keep_sound": bool(d.get("keep_sound", True)),
        "remove_text": bool(d.get("remove_text", False)),
        "retries": 1 if d.get("auto_retry") else 0,
    }
    if not settings["video_file"]:
        return jsonify({"error": "Add the video first."}), 400
    try:
        motion_studio.clean_swaps(settings["swaps"])
    except motion_studio.MotionError as e:
        return jsonify({"error": str(e)}), 400

    job_id = str(_uuid_s.uuid4())

    def factory():
        for event in motion_studio.swap_stream(**settings):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    kb.save_studio_clip(settings["extra"], _json_s.dumps(dict(
                        {k: event.get(k) for k in
                         ("mode", "model_label", "seconds", "swaps", "keep_sound", "cost",
                          "shots", "remove_text", "warnings", "swap_job", "shot_info")},
                        provider="kling-motion")),
                        event["filename"])
                except Exception:
                    pass
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/motion-swap-redo", methods=["POST"])
def motion_swap_redo():
    """🔁 Redo one shot of a finished swap clip (one paid Kling run)."""
    import uuid as _uuid_r
    import json as _json_r
    import motion_studio

    d = request.json or {}
    swap_job, shot = str(d.get("swap_job") or ""), d.get("shot")
    if not swap_job or not str(shot).isdigit():
        return jsonify({"error": "Missing clip or shot."}), 400
    job_id = str(_uuid_r.uuid4())

    def factory():
        for event in motion_studio.redo_shot_stream(swap_job, int(shot)):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    kb.save_studio_clip("", _json_r.dumps(dict(
                        {k: event.get(k) for k in
                         ("mode", "model_label", "seconds", "swaps", "keep_sound", "cost",
                          "shots", "remove_text", "warnings", "redo_of", "swap_job", "shot_info")},
                        provider="kling-motion")),
                        event["filename"])
                except Exception:
                    pass
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/motion-history", methods=["GET"])
def motion_history():
    return jsonify(kb.list_studio_clips("kling-motion"))


@app.route("/api/motion-history/<int:cid>", methods=["DELETE"])
def delete_motion_history(cid):
    kb.delete_studio_clip(cid)
    return jsonify({"ok": True})


# ── Dreamina Studio (BytePlus ModelArk) ────────────────────────────────────
# Clip Studio's twin on a different provider. Same job queue, same poller, and
# deliberately the same saved-prompt library — a prompt is a prompt, and having
# to re-save one to use it on the other model would be a nuisance, not a
# feature. The clip history IS separate, filtered by the provider recorded on
# each row, because a list of clips you cannot regenerate from that tab is just
# clutter.

@app.route("/api/dreamina-options")
def dreamina_options():
    import dreamina_studio
    import byteplus_client
    ok, msg = byteplus_client.check_account()
    return jsonify({**dreamina_studio.options(),
                    "account_ok": ok, "account_message": msg})


@app.route("/api/dreamina-estimate", methods=["POST"])
def dreamina_estimate():
    import dreamina_studio
    d = request.json or {}
    model = d.get("model") or dreamina_studio.DEFAULT_MODEL
    seconds = dreamina_studio.clamp_seconds(
        d.get("seconds") or dreamina_studio.MIN_SECONDS, model)
    return jsonify({
        "seconds": seconds,
        "usd": dreamina_studio.estimate_cost(
            seconds, d.get("resolution"), d.get("aspect") or "16:9",
            model, bool(d.get("audio", True))),
    })


@app.route("/api/dreamina-reference", methods=["POST"])
def dreamina_reference():
    """Prepare an upload or a pasted URL for whichever mode it is going into.

    Returns a data URI rather than a hosted link: BytePlus has no file storage
    and takes the image inline, so what comes back here is literally the bytes
    the model receives — which makes the thumbnail an honest preview.

    `mode` is "first_frame" (cropped to the chosen ratio, because the output
    copies that frame's shape) or "reference" (left as it is, because an
    @Image reference is material to read, not a frame to start from).
    """
    import dreamina_studio
    d = request.json if request.is_json else {}
    aspect = request.form.get("aspect") or (d or {}).get("aspect") or "16:9"
    mode = request.form.get("mode") or (d or {}).get("mode") or "first_frame"
    try:
        f = request.files.get("file")
        if f:
            raw = f.read()
        else:
            url = (request.form.get("url") or (d or {}).get("url") or "").strip()
            if not url:
                return jsonify({"error": "Upload an image or paste an image URL."}), 400
            raw = dreamina_studio.fetch_reference(url)
        return jsonify({"url": dreamina_studio.prepare_reference(raw, aspect, mode)})
    except dreamina_studio.DreaminaError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/dreamina-reference-video", methods=["POST"])
def dreamina_reference_video():
    """Convert and keep an uploaded clip for use as @Video1…"""
    import dreamina_studio
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No video"}), 400
    try:
        return jsonify(dreamina_studio.prepare_reference_video(f.read()))
    except dreamina_studio.DreaminaError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/dreamina-idea-image", methods=["POST"])
def dreamina_idea_image():
    """Prepare a photo for the prompt writer to look at."""
    import clip_studio
    import dreamina_studio
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    try:
        return jsonify(dreamina_studio.prepare_idea_image(f.read()))
    except clip_studio.ClipError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/dreamina-write-prompt", methods=["POST"])
def dreamina_write_prompt():
    import uuid as _uuid_dw
    import dreamina_studio

    d = request.json or {}
    idea = (d.get("idea") or "").strip()
    photos = d.get("photos") or []
    refs = d.get("reference_images") or []

    # Show the writer the references themselves when the user has not attached
    # separate idea photos. Naming @Image1 without ever seeing it is guesswork,
    # and the references are already uploaded — there is nothing to ask for.
    shown = 0
    if refs and not photos:
        photos = dreamina_studio.photos_from_references(refs)
        shown = len(photos)

    if not idea and not photos:
        return jsonify({"error": "Describe your idea, or attach a photo."}), 400

    job_id = str(_uuid_dw.uuid4())
    _run_video_job(job_id, lambda: dreamina_studio.write_prompt_stream(
        idea,
        model=d.get("model") or dreamina_studio.DEFAULT_MODEL,
        seconds=d.get("seconds") or dreamina_studio.MIN_SECONDS,
        aspect=d.get("aspect") or "16:9",
        has_image=bool(d.get("has_image")),
        photos=photos,
        angle=d.get("angle") or "",
        references=int(d.get("references") or len(refs)),
        references_shown=shown,
        videos=int(d.get("videos") or 0),
        end_frame=bool(d.get("end_frame")),
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/dreamina-angles", methods=["POST"])
def dreamina_angles():
    import uuid as _uuid_da
    import dreamina_studio

    d = request.json or {}
    job_id = str(_uuid_da.uuid4())
    _run_video_job(job_id, lambda: dreamina_studio.generate_angles_stream(
        url=d.get("url") or "",
        photos=d.get("photos") or [],
        note=d.get("note") or "",
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/dreamina-refine-prompt", methods=["POST"])
def dreamina_refine_prompt():
    import uuid as _uuid_dr
    import dreamina_studio

    d = request.json or {}
    current = (d.get("prompt") or "").strip()
    instructions = (d.get("instructions") or "").strip()
    if not current:
        return jsonify({"error": "There is no prompt to change yet."}), 400
    if not instructions:
        return jsonify({"error": "Say what you would like changed."}), 400

    photos = d.get("photos") or []
    refs = d.get("reference_images") or []
    shown = 0
    if refs and not photos:
        photos = dreamina_studio.photos_from_references(refs)
        shown = len(photos)

    job_id = str(_uuid_dr.uuid4())
    _run_video_job(job_id, lambda: dreamina_studio.refine_prompt_stream(
        current, instructions,
        model=d.get("model") or dreamina_studio.DEFAULT_MODEL,
        seconds=d.get("seconds") or dreamina_studio.MIN_SECONDS,
        aspect=d.get("aspect") or "16:9",
        has_image=bool(d.get("has_image")),
        photos=photos,
        angle=d.get("angle") or "",
        references=int(d.get("references") or len(refs)),
        references_shown=shown,
        videos=int(d.get("videos") or 0),
        end_frame=bool(d.get("end_frame")),
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/dreamina-generate-start", methods=["POST"])
def dreamina_generate_start():
    import uuid as _uuid_dg
    import json as _json_dg
    import dreamina_studio

    d = request.json or {}
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Write a prompt first."}), 400

    settings = {
        "model": d.get("model") or dreamina_studio.DEFAULT_MODEL,
        "seconds": d.get("seconds") or dreamina_studio.MIN_SECONDS,
        "resolution": d.get("resolution"),
        "aspect": d.get("aspect") or "16:9",
        "audio": bool(d.get("audio", True)),
        "container": d.get("container") or "mp4",
        "image_url": d.get("image_url") or None,
        "last_image_url": d.get("last_image_url") or None,
        "reference_images": d.get("reference_images") or [],
    }

    videos = []
    for v in d.get("reference_videos") or []:
        name = (v or {}).get("filename") or ""
        if not dreamina_studio.reference_video_path(name):
            return jsonify({"error": "A reference video is gone from the server "
                                     "(they are kept %d days). Upload it again."
                                     % dreamina_studio.REF_VIDEO_KEEP_DAYS}), 400
        url, problem = _public_video_url(name, d.get("origin") or "")
        if problem:
            return jsonify({"error": problem.replace("Editing", "A reference video")
                                            .replace("edit a clip", "use reference videos")
                                            .replace("editing", "reference videos")}), 400
        videos.append({"url": url, "seconds": v.get("seconds")})
    settings["reference_videos"] = videos

    job_id = str(_uuid_dg.uuid4())

    def factory():
        for event in dreamina_studio.generate_stream(prompt, **settings):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    # `cost` here is the real one, worked out from the token
                    # count BytePlus returned — not the pre-flight estimate.
                    kb.save_studio_clip(prompt, _json_dg.dumps(dict(
                        {k: event.get(k) for k in
                         ("model", "model_label", "seconds", "resolution",
                          "aspect", "audio", "container", "cost", "tokens")},
                        provider="byteplus")),
                        event["filename"])
                except Exception:
                    pass          # a history row is not worth losing the clip over
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


def _public_video_url(filename, origin=""):
    """A URL BytePlus can fetch one of our finished clips from.

    Unlike images, ARK has no inline form for video — it goes and gets the file
    itself. So editing only works when this app is reachable from the internet,
    and the honest failure is a message saying so rather than a task that dies
    at BytePlus with a fetch error.

    Preference order: an explicitly configured base URL, then Railway's own
    public domain, then whatever origin the browser is being served from.
    """
    from urllib.parse import urlparse

    base = (os.getenv("PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if not base:
        domain = (os.getenv("RAILWAY_PUBLIC_DOMAIN") or "").strip().rstrip("/")
        if domain:
            base = domain if domain.startswith("http") else "https://" + domain
    if not base:
        base = (origin or "").strip().rstrip("/")
    if not base:
        return None, ("This clip has no public address. Editing needs the app to be "
                      "reachable from the internet — it works on Railway.")

    host = (urlparse(base).hostname or "").lower()
    private = (host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
               or host.endswith(".local")
               or host.startswith(("192.168.", "10.", "172.16.", "172.17.",
                                   "172.18.", "172.19.", "172.2", "172.30.",
                                   "172.31.")))
    if private:
        return None, ("Editing runs on BytePlus's servers, and they have to download the "
                      "clip — which they cannot do from %s. Use the app on Railway to "
                      "edit a clip." % (host or "this address"))

    return "%s/generated-videos/%s" % (base, filename), None


@app.route("/api/dreamina-edit-start", methods=["POST"])
def dreamina_edit_start():
    """Re-generate an existing clip with a change applied."""
    import uuid as _uuid_de
    import json as _json_de
    import dreamina_studio

    d = request.json or {}
    instructions = (d.get("instructions") or "").strip()
    filename = (d.get("filename") or "").strip()
    if not instructions:
        return jsonify({"error": "Say what should change about the clip."}), 400
    if not filename or "/" in filename or "\\" in filename:
        return jsonify({"error": "Which clip should be edited?"}), 400

    source_url, problem = _public_video_url(filename, d.get("origin") or "")
    if problem:
        return jsonify({"error": problem}), 400

    settings = {
        "resolution": d.get("resolution") or "720p",
        "aspect": d.get("aspect") or "16:9",
        "audio": bool(d.get("audio", True)),
        "container": d.get("container") or "mp4",
        "source_seconds": d.get("seconds"),
        "reference_images": d.get("reference_images") or [],
        "model": d.get("model") or dreamina_studio.DEFAULT_MODEL,
    }

    job_id = str(_uuid_de.uuid4())

    def factory():
        for event in dreamina_studio.edit_stream(source_url, instructions, **settings):
            if event.get("type") == "done" and event.get("filename"):
                try:
                    kb.save_studio_clip(event.get("prompt") or instructions,
                        _json_de.dumps(dict(
                            {k: event.get(k) for k in
                             ("model", "model_label", "seconds", "resolution",
                              "aspect", "audio", "container", "cost", "tokens")},
                            provider="byteplus", edited_from=filename)),
                        event["filename"])
                except Exception:
                    pass          # a history row is not worth losing the clip over
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/dreamina-portraits", methods=["GET"])
def dreamina_portraits():
    import time as _t
    import dreamina_studio
    now = _t.time()
    out = []
    for row in kb.list_dreamina_portraits():
        age_days = (now - row["created_ts"]) / 86400.0
        out.append({k: row[k] for k in ("id", "prompt", "aspect", "size", "created_ts")} | {
            "thumb": "/dreamina-portraits/%s" % row["filename"],
            "age_days": round(age_days, 2),
            "trusted": age_days < dreamina_studio.PORTRAIT_TRUST_DAYS,
        })
    return jsonify({"portraits": out, "usd": dreamina_studio.SEEDREAM_USD})


@app.route("/api/dreamina-portrait", methods=["POST"])
def dreamina_portrait():
    """Generate one AI character on Seedream. Synchronous, 10-40 s."""
    import time as _t
    import byteplus_client
    import dreamina_studio
    d = request.json or {}
    try:
        started = _t.time()
        photos = d.get("photos") or []
        made = dreamina_studio.generate_portrait(d.get("prompt"), d.get("aspect") or "9:16",
                                                 photos=photos)
        pid = kb.save_dreamina_portrait(made["prompt"], made["aspect"],
                                        made["size"], made["remote_url"], made["filename"], started)
        return jsonify({"id": pid, "usd": made["usd"], "size": made["size"],
                        "prompt": made["prompt"], "photos_read": len(photos)})
    except (dreamina_studio.DreaminaError, byteplus_client.ArkError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/dreamina-portraits/<int:pid>/input", methods=["GET"])
def dreamina_portrait_input(pid):
    """The exact thing Seedance should receive for this character."""
    import dreamina_studio
    row = kb.get_dreamina_portrait(pid)
    if not row:
        return jsonify({"error": "That character no longer exists."}), 404
    try:
        url, how = dreamina_studio.portrait_input(row)
        return jsonify({"url": url, "how": how, "aspect": row["aspect"],
                        "thumb": "/dreamina-portraits/%s" % row["filename"]})
    except dreamina_studio.DreaminaError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/dreamina-portraits/<int:pid>", methods=["DELETE"])
def delete_dreamina_portrait(pid):
    import dreamina_studio
    row = kb.get_dreamina_portrait(pid)
    if row and row.get("filename"):
        path = os.path.join(dreamina_studio.PORTRAIT_DIR, row["filename"])
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
    kb.delete_dreamina_portrait(pid)
    return jsonify({"ok": True})


@app.route("/dreamina-portraits/<path:filename>")
def serve_dreamina_portrait(filename):
    import dreamina_studio
    return send_from_directory(dreamina_studio.PORTRAIT_DIR, filename)


@app.route("/api/dreamina-history", methods=["GET"])
def dreamina_history():
    return jsonify(kb.list_studio_clips("byteplus"))


@app.route("/api/dreamina-history/<int:cid>", methods=["DELETE"])
def delete_dreamina_history(cid):
    kb.delete_studio_clip(cid)
    return jsonify({"ok": True})


# ── Omni Studio (Gemini Omni Flash 1.2 on fal) ─────────────────────────────
# Dreamina Studio's twin on Google's model. Photo prep, reference videos, idea
# photos, angles and AI characters reuse the /api/dreamina-* routes; what is
# model-specific is here. History rows carry provider "omni".

@app.route("/api/omni-options")
def omni_options():
    import omni_studio
    import fal_client
    ok, msg = fal_client.check_account()
    return jsonify({**omni_studio.options(), "account_ok": ok, "account_message": msg})


def _omni_writer_job(stream_fn, d, *lead):
    import uuid as _uuid_ow
    import dreamina_studio
    import omni_studio
    photos = d.get("photos") or []
    refs = d.get("reference_images") or []
    shown = 0
    if refs and not photos:
        photos = dreamina_studio.photos_from_references(refs)
        shown = len(photos)
    if not lead[0] and not photos:
        return jsonify({"error": "Describe your idea, or attach a photo."}), 400
    job_id = str(_uuid_ow.uuid4())
    _run_video_job(job_id, lambda: stream_fn(
        *lead,
        model=d.get("model") or omni_studio.DEFAULT_MODEL,
        seconds=d.get("seconds") or 8,
        aspect=d.get("aspect") or "16:9",
        has_image=bool(d.get("has_image")),
        photos=photos,
        angle=d.get("angle") or "",
        references=int(d.get("references") or len(refs)),
        references_shown=shown,
        videos=int(d.get("videos") or 0),
        end_frame=bool(d.get("end_frame")),
    ))
    return jsonify({"job_id": job_id})


@app.route("/api/omni-write-prompt", methods=["POST"])
def omni_write_prompt():
    import omni_studio
    d = request.json or {}
    return _omni_writer_job(omni_studio.write_prompt_stream, d, (d.get("idea") or "").strip())


@app.route("/api/omni-refine-prompt", methods=["POST"])
def omni_refine_prompt():
    import omni_studio
    d = request.json or {}
    current = (d.get("prompt") or "").strip()
    instructions = (d.get("instructions") or "").strip()
    if not current:
        return jsonify({"error": "There is no prompt to change yet."}), 400
    if not instructions:
        return jsonify({"error": "Say what you would like changed."}), 400
    return _omni_writer_job(omni_studio.refine_prompt_stream, d, current, instructions)


def _omni_save(event, prompt, extra=None):
    import json as _json_os
    try:
        kb.save_studio_clip(prompt, _json_os.dumps(dict(
            {k: event.get(k) for k in ("model", "model_label", "seconds", "resolution",
                                       "aspect", "audio", "container", "cost", "no_text",
                                       "end_frame")},
            provider="omni", **(extra or {}))), event["filename"])
    except Exception:
        pass          # a history row is not worth losing the clip over


@app.route("/api/omni-generate-start", methods=["POST"])
def omni_generate_start():
    import uuid as _uuid_og
    import omni_studio
    d = request.json or {}
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Write a prompt first."}), 400
    settings = {
        "model": d.get("model") or omni_studio.DEFAULT_MODEL,
        "seconds": d.get("seconds") or 8,
        "resolution": d.get("resolution"),
        "aspect": d.get("aspect") or "16:9",
        "container": d.get("container") or "mp4",
        "image_url": d.get("image_url") or None,
        "reference_images": d.get("reference_images") or [],
        "reference_videos": d.get("reference_videos") or [],
        "no_text": bool(d.get("no_text")),
        "last_image_url": d.get("last_image_url") or None,
    }
    job_id = str(_uuid_og.uuid4())

    def factory():
        for event in omni_studio.generate_stream(prompt, **settings):
            if event.get("type") == "done" and event.get("filename"):
                _omni_save(event, prompt)
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/omni-edit-start", methods=["POST"])
def omni_edit_start():
    import uuid as _uuid_oe
    import omni_studio
    d = request.json or {}
    instructions = (d.get("instructions") or "").strip()
    filename = (d.get("filename") or "").strip()
    if not instructions:
        return jsonify({"error": "Say what should change about the clip."}), 400
    if not filename or "/" in filename or "\\" in filename:
        return jsonify({"error": "Which clip should be edited?"}), 400
    job_id = str(_uuid_oe.uuid4())

    def factory():
        for event in omni_studio.edit_stream(
                filename, instructions,
                resolution=d.get("resolution") or "720p",
                aspect=d.get("aspect") or "16:9",
                container=d.get("container") or "mp4",
                source_seconds=d.get("seconds"),
                model=d.get("model") or omni_studio.DEFAULT_MODEL,
                no_text=bool(d.get("no_text"))):
            if event.get("type") == "done" and event.get("filename"):
                _omni_save(event, event.get("prompt") or instructions,
                           {"edited_from": filename})
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/omni-clean-start", methods=["POST"])
def omni_clean_start():
    """🧽 Take burned-in captions/titles out of a finished clip (no video model)."""
    import uuid as _uuid_oc
    import caption_cleaner
    import omni_studio
    d = request.json or {}
    filename = (d.get("filename") or "").strip()
    if not filename or "/" in filename or "\\" in filename:
        return jsonify({"error": "Which clip should be cleaned?"}), 400
    path = omni_studio._local_video(filename)
    if not path:
        return jsonify({"error": "That clip is no longer on the server."}), 404
    src = next((c for c in kb.list_studio_clips("omni") if c.get("filename") == filename), None)
    prompt = (src or {}).get("prompt") or "Text removed from " + filename
    keep = {k: d.get(k) for k in ("model", "model_label", "seconds", "resolution",
                                  "aspect", "audio", "container")}
    job_id = str(_uuid_oc.uuid4())

    def factory():
        for event in caption_cleaner.clean_stream(path):
            if event.get("type") == "done" and event.get("filename"):
                event = dict(keep, **event)
                event["cleaned"] = True
                _omni_save(event, prompt, {"cleaned_from": filename,
                                           "removed_text": event.get("removed")})
            yield event

    _run_video_job(job_id, factory)
    return jsonify({"job_id": job_id})


@app.route("/api/omni-history", methods=["GET"])
def omni_history():
    return jsonify(kb.list_studio_clips("omni"))


@app.route("/api/omni-history/<int:cid>", methods=["DELETE"])
def delete_omni_history(cid):
    kb.delete_studio_clip(cid)
    return jsonify({"ok": True})


@app.route("/generated-videos/<path:filename>")
def serve_generated_video(filename):
    import video_assembler
    return send_from_directory(video_assembler.OUTPUT_DIR, filename)


@app.route("/api/shopify-products")
def shopify_products():
    """Lightweight product list for the Video Cloner picker."""
    import shopify_client as sc
    try:
        products = sc.list_products()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    out = []
    for p in products:
        images = p.get("images") or []
        variants = p.get("variants") or []
        out.append({
            "id": p.get("id"),
            "title": p.get("title"),
            "description": p.get("body_html") or "",
            "price": variants[0].get("price") if variants else None,
            "image": (images[0].get("src") if images else None) or (p.get("image") or {}).get("src"),
            "url": f"https://{sc.SHOP}/products/{p.get('handle')}",
        })
    return jsonify(out)


@app.route("/api/set-local-agent", methods=["POST"])
def set_local_agent():
    url = request.json.get("url", "")
    os.environ["LOCAL_AGENT_URL"] = url
    print(f"[server] Local agent URL set: {url}")
    return jsonify({"ok": True})


# ── Product Hunter (CJ Dropshipping) ───────────────────────────────────────
# Search runs synchronously — at most five pages, about a second each on a free
# CJ account. Scoring is a job on the shared video poller, because Claude on
# 60 products with photos takes long enough to want progress lines.

@app.route("/api/cj-options")
def cj_options():
    import cj_client
    import viral_scout
    ok, msg = cj_client.check_account()
    return jsonify({
        **viral_scout.options(),
        "sorts": [{"key": k, "label": v["label"]} for k, v in cj_client.SORTS.items()],
        "default_sort": cj_client.DEFAULT_SORT,
        "countries": [{"key": k, "label": v} for k, v in cj_client.COUNTRIES.items()],
        "max_pages": cj_client.MAX_PAGES,
        "account_ok": ok, "account_message": msg,
    })


@app.route("/api/cj-search", methods=["POST"])
def cj_search():
    import cj_client
    d = request.json or {}
    try:
        return jsonify(cj_client.search(
            keyword=(d.get("keyword") or "").strip(),
            sort=d.get("sort") or cj_client.DEFAULT_SORT,
            price_min=d.get("price_min"), price_max=d.get("price_max"),
            listed_min=d.get("listed_min"), listed_max=d.get("listed_max"),
            days=d.get("days") or None,
            country=d.get("country") or "", free_shipping=bool(d.get("free_shipping")),
            video_only=bool(d.get("video_only")), pages=d.get("pages") or 1,
        ))
    except cj_client.CJError as e:
        return jsonify({"error": str(e)}), 400
    except _req.RequestException as e:
        return jsonify({"error": f"Could not reach CJ: {type(e).__name__}"}), 502


@app.route("/api/cj-product/<pid>")
def cj_product(pid):
    import cj_client
    try:
        return jsonify(cj_client.product_detail(pid))
    except cj_client.CJError as e:
        return jsonify({"error": str(e)}), 400
    except _req.RequestException as e:
        return jsonify({"error": f"Could not reach CJ: {type(e).__name__}"}), 502


@app.route("/api/cj-score-start", methods=["POST"])
def cj_score_start():
    import uuid as _uuid_cj
    import viral_scout
    d = request.json or {}
    products = d.get("products") or []
    if not products:
        return jsonify({"error": "Search first — there is nothing to score."}), 400
    job_id = str(_uuid_cj.uuid4())
    feedback = kb.list_cj_feedback()
    _run_video_job(job_id, lambda: viral_scout.score_stream(
        products, d.get("traits") or [], d.get("custom") or "", feedback))
    return jsonify({"job_id": job_id})


@app.route("/api/cj-feedback", methods=["GET", "POST"])
def cj_feedback():
    if request.method == "GET":
        return jsonify(kb.list_cj_feedback())
    d = request.json or {}
    product = d.get("product") or {}
    verdict = d.get("verdict")
    if not product.get("id") or verdict not in ("like", "dislike"):
        return jsonify({"error": "Need a product and a verdict."}), 400
    kb.save_cj_feedback(product, verdict, (d.get("note") or "").strip())
    return jsonify({"ok": True})


@app.route("/api/cj-feedback/<pid>", methods=["DELETE"])
def delete_cj_feedback(pid):
    kb.delete_cj_feedback(pid)
    return jsonify({"ok": True})


@app.route("/api/cj-presets", methods=["GET", "POST"])
def cj_presets():
    """Saved search + trait setups. Stored as JSON in saved_prompts, kind 'cj_preset'."""
    if request.method == "GET":
        return jsonify(kb.list_prompts("cj_preset"))
    d = request.json or {}
    title = (d.get("title") or "").strip()
    if not title or not isinstance(d.get("settings"), dict):
        return jsonify({"error": "Name the preset."}), 400
    pid = kb.save_prompt(title, json.dumps(d["settings"]), kind="cj_preset")
    return jsonify({"ok": True, "id": pid})


@app.route("/api/cj-presets/<int:pid>", methods=["DELETE"])
def delete_cj_preset(pid):
    kb.delete_prompt(pid)
    return jsonify({"ok": True})


# ── Image Generator Proxy ──────────────────────────────────────────────────

IMG_GEN = "http://localhost:5001"


def _proxy(path, method, stream=False):
    url = f"{IMG_GEN}/{path}"
    if method == "POST":
        if request.content_type and "multipart" in request.content_type:
            r = _req.post(url, data=request.form, files={
                k: (v.filename, v.stream, v.content_type)
                for k, v in request.files.items()
            }, timeout=180)
        elif request.is_json:
            r = _req.post(url, json=request.get_json(), stream=True, timeout=300)
        else:
            r = _req.post(url, data=request.get_data(), timeout=30)
    else:
        r = _req.get(url, params=request.args, stream=stream, timeout=60)
    return r


@app.route("/imagegen")
@app.route("/imagegen/")
def imagegen_root():
    r = _proxy("", "GET")
    return Response(r.content, content_type=r.headers.get("Content-Type", "text/html"))


@app.route("/imagegen/<path:path>", methods=["GET", "POST"])
def imagegen_proxy(path):
    stream = request.method == "GET" and "generate" in path
    r = _proxy(path, request.method, stream=stream)
    ct = r.headers.get("Content-Type", "application/octet-stream")
    if "event-stream" in ct:
        return Response(stream_with_context(r.iter_content(chunk_size=None)),
                        content_type=ct,
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return Response(r.content, content_type=ct, status=r.status_code)


@app.route("/user-uploads/<filename>")
def serve_user_upload(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/uploads/<path:filename>")
def proxy_uploads(filename):
    r = _req.get(f"{IMG_GEN}/uploads/{filename}", timeout=10)
    return Response(r.content, content_type=r.headers.get("Content-Type", "image/jpeg"))


@app.route("/generated/<path:filename>")
def proxy_generated(filename):
    r = _req.get(f"{IMG_GEN}/generated/{filename}", timeout=10)
    return Response(r.content, content_type=r.headers.get("Content-Type", "image/png"))


# ── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    print(f"Shopify AI Agent running on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
