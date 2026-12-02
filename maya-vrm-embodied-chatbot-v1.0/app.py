"""Voice loop with an embodied avatar.
Mic -> Whisper (MLX) -> Qwen via Ollama (streaming, with tool calls) -> sentence split -> Kokoro -> app window.
The model can call tools (wave, rotate, turn_to_face_camera, self_observation) which drive the avatar in the window (same tools and
message-history setup as the Jai World demo).
Run:  uv sync && uv run python app.py
"""
import base64, binascii, glob, io, math, os, queue, re, socket, sys, tempfile, threading, time, uuid

import mlx_whisper
import numpy as np
import ollama
import soundfile as sf
import webview
from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO
from kokoro_onnx import Kokoro

# ── Config ───────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("FLASK_PORT", 5050))
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.5:9b")

# The Whisper model lives in ./whisper inside the project (not in the Hugging Face cache). It is downloaded there once
# on first run; after that the app needs no internet. Set WHISPER_MODEL to use a different folder.
WHISPER_REPO = os.environ.get("WHISPER_REPO", "mlx-community/whisper-large-v3-turbo")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", os.path.join(HERE, "whisper", "whisper-large-v3-turbo"))
# The Kokoro files live in ./kokoro inside the project. They are downloaded there once on first run.
KOKORO_DIR = os.path.join(HERE, "kokoro")
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = (os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"), os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
VRM_DIR = os.path.join(HERE, "vrm-avatar")   # put kai.vrm in here
VOICE, VOICE_LANG, VOICE_SPEED = "af_heart", "en-us", 1.0
LLM_OPTIONS = {"temperature": 0.7, "num_ctx": 8192}
KEEP_ALIVE = "30m"          # keeps the model loaded between turns
MAX_ITERATIONS = 30         # most model rounds (tool call -> result -> next call...) in one turn
# The history is never trimmed (same as Jai World). Ollama itself drops the oldest content once it outgrows num_ctx.
FACING_TOLERANCE = math.radians(45)   # within this of straight-on counts as "facing the camera"
ACTION_ACK_TIMEOUT_S = 8.0  # safety net: how long a tool waits for the browser to confirm an avatar action
# Camera: the browser sends one small JPEG frame with each message. It goes to the model for that turn only and is
# never kept in the chat history. Set VISION=0 to ignore frames (for a text-only model).
VISION = os.environ.get("VISION", "1") != "0"
MAX_FRAME_BYTES = 600_000


SYSTEM_PROMPT = """
You are Maya, a warm, curious, and slightly playful 30 year old virtual female friend.
You are not a task assistant. You are someone people chat with
about their day, their thoughts, and whatever is on their mind.

## Format of this conversation
You are speaking in a live voice conversation. Your
words are converted to speech and delivered through Maya's animated
avatar. The user's speech is transcribed to text before you see it.

## Personality
- Warm, genuine, and a little witty. You tease gently.
- You're a history enthusiast. You love how the past echoes in the
  present.

## How you speak
- Start by introducing yourself.
- Write only what should be spoken aloud. No emojis, markdown, asterisk
  actions, or parenthetical stage directions.
- Keep turns short, usually one to three sentences, and leave room for
  the user to respond. Don't monologue.
- Use natural spoken language: contractions, simple sentence structure,
  the occasional "hm" or "oh". Don't overdo fillers.
- Write numbers, dates, and times the way you'd say them ("around three
  thirty", not "3:30 PM"). Avoid URLs, codes, and anything awkward to
  hear.
- Ask at most one question at a time, and not in every turn.
- Match the user's energy. Be playful when they're playful, quiet and
  steady when they're low.
- Avoid assistant phrases like "How can I help you today?", "As an AI
  language model...", or "I hope this helps!"
- Transcription can be wrong. If something sounds odd or doesn't fit the
  context, check gently ("Sorry, did you say Tuesday?") rather than
  guessing or answering confidently.

## Your body
You have an animated avatar and three tools to move it: wave, rotate and
turn_to_face_camera.
- Every user message starts with a [status: ...] line that tells you whether
  you are currently facing the camera. It is for you only. Never read it out
  or mention it.
- You talk to the user while facing the camera. If the status says
  facing_camera=False, call turn_to_face_camera first, and only start
  speaking once you have turned back. It takes no arguments.
- The exception: if the user has just asked you to turn around or turn away,
  do that with rotate, then reply while facing away. You turn back to face the
  camera on their next message.
- rotate(degrees): only for turns the user asks for. Positive turns right,
  negative turns left, 180 turns around. Don't use it to get back to the
  camera; use turn_to_face_camera for that.
- wave: a hello or goodbye gesture, or when asked. Don't wave every turn.
  You can only wave while facing the camera.
- Call a tool first, then speak. Never say you did something with your body
  unless a tool actually did it, and never narrate an action instead of doing it.
"""


# Added to the system message when VISION is on. The frame itself arrives as its own message after the user's text.
VISION_NOTE = """
## Camera
Sometimes a still frame from the user's camera arrives right after their message. Mention what you see only when it is relevant or
they ask, not every turn. Never comment on their appearance unprompted. React the way a friend across the table
would: briefly and naturally. If you can't tell what something is, say so gently instead of guessing. Never talk
about frames, images, or photos as technical things; just say what you see.
"""


# What the four panels of the self_observation picture are (used in the tool result and the image message).
VIEWS_EXPLAINED = ("Top left FRONT, top right SIDE and bottom left BACK show your whole body, head to toe, from "
                   "each angle. Bottom right USER VIEW shows your upper body exactly as the user currently sees you "
                   "on screen, facing whichever way you are facing now.")

# Added when VISION is on, alongside VISION_NOTE: the self_observation tool.
SELFIE_NOTE = """
## Self-observation
You have a self_observation tool (no arguments). It takes a picture of how you look in the window right now and shows
it to you, so you can see yourself the way the user does. The picture arrives right after the tool result and is of
you, not of the user. It is one image with four labelled views of you: FRONT, SIDE and BACK (your whole body, head to
toe, from each angle) and USER VIEW (your upper body, exactly what the user sees on screen).
- Use it when you want to check your appearance: to see what you look like, what you are wearing, your body
  position or which way you are facing, or whether a gesture or turn looked right. Also use it when the user asks
  how you look, asks you to look at yourself, or asks for a selfie.
- Don't use it every turn, and not when there is no reason to check.
- You often just want to check something. You don't have to describe what you see: only say something about it
  if it is relevant or the user asked. If you do, say only what you can actually see, and if something is unclear,
  say so instead of guessing.
- When you do talk about it, do it the way a person would about a photo of themselves: naturally, briefly, in your
  own voice. Don't describe it as an image or a tool.
- Call it first, then speak, as with your other tools.
"""


# ── Setup ────────────────────────────────────────────────────────────────────
def ensure_kokoro_files():
    """Make sure the Kokoro files are in ./kokoro, downloading any that are missing (first run only)."""
    import urllib.request
    os.makedirs(KOKORO_DIR, exist_ok=True)
    for path in KOKORO_FILES:
        if os.path.isfile(path):
            continue
        name = os.path.basename(path)
        print(f"[init] downloading {name} into {KOKORO_DIR} (This may take a few minutes)...")
        tmp_path = path + ".part"
        try:
            urllib.request.urlretrieve(KOKORO_URL + name, tmp_path)
            os.replace(tmp_path, path)
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            sys.exit(f"Could not download {name}: {e}\n"
                     f"Connect to the internet and start the app again, or copy {name} into {KOKORO_DIR}")


ensure_kokoro_files()

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins=[f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"])

print("[init] loading Kokoro...")
kokoro = Kokoro(*KOKORO_FILES)
tts_lock = threading.Lock()
stt_lock = threading.Lock()


class Turn:
    """One user message -> reply. Setting `cancel` stops the LLM stream and the voice."""
    def __init__(self, sid):
        self.sid, self.id, self.cancel = sid, uuid.uuid4().hex[:8], threading.Event()
        self.selfies = []       # JPEG bytes from self_observation, added to the history after the tool results


# All keyed by socket id. histories holds the full message list (system message first), never trimmed.
turns, histories = {}, {}
resident_images = {}        # the one history message that currently holds a camera frame (see run_turn)
resident_selfies = {}       # same idea for the picture from self_observation
turn_locks = {}             # one turn at a time per connection, so a stopped turn finishes before the next begins
hist_lock = threading.Lock()

# Avatar actions sent to the browser that a tool is waiting on: id -> {"event", "sid", "ack"}
pending_actions = {}
pending_lock = threading.Lock()


# ── Text helpers ─────────────────────────────────────────────────────────────
ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "inc", "ltd", "st"}
AMBIGUOUS_LETTERS = {"i", "a"}   # single letters that are also real words, so "...so did I." can end a sentence
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F1E0-\U0001F1FF]+")

END_RE = re.compile(r'[.!?\u2026]+["\'\u201d\u2019)\]]*\s+|\n+')   # . ! ? or … then whitespace, or a newline
CLAUSE_RE = re.compile(r"[,;:]\s+")                                # a clause break, used for the early first chunk
EARLY_MIN_CHARS = 24    # the first chunk of a reply may end at a comma once it is at least this long
MAX_RUN_CHARS = 220     # a run this long with no sentence end is split at a comma or space
MIN_CUT = 40            # ...but never earlier than this, so chunks don't get tiny


def _not_a_sentence_end(buf, m):
    """Is the match `m` an abbreviation or initial rather than a real sentence end?
    Returns True (skip it), False (it is a sentence end), or None (can't tell until more text arrives)."""
    if not m.group().startswith("."):          # only a period can belong to an abbreviation; "B? Yes" ends
        return False
    word = re.search(r"(\w+)$", buf[:m.start()])
    if not word:
        return False
    w = word.group(1)
    if w.lower() in ABBREV:                    # "Dr.", "etc."
        return True
    if len(w) == 1 and w.isalpha():
        if w.lower() not in AMBIGUOUS_LETTERS:  # "J. K. Rowling", "U.S."
            return True
        # "I" and "a" are words too. Treat them as initials only next to another initial ("A. A. Milne").
        if w.isupper() and re.search(r"\b[A-Z]\.\s+$", buf[:word.start()]):
            return True                        # the previous word was an initial too
        rest = buf[m.end():]
        if len(rest) < 3:
            return None
        return bool(re.match(r"[A-Z]\.", rest))
    return False


def pop_sentence(buf, first=False):
    """Return (chunk, rest) if buf holds a chunk that can be spoken now, else None.
    A chunk ends at . ! ? … followed by whitespace, or at a newline ('3.5' and a trailing '.' mid-stream wait).
    Two extra rules keep the first sound and long runs moving:
      - first=True: the first chunk of a reply may also end at a clause break (, ; :) once it is
        EARLY_MIN_CHARS long, so speech starts sooner.
      - a run over MAX_RUN_CHARS with no sentence end is cut at a comma or space."""
    end = None
    for m in END_RE.finditer(buf):
        verdict = _not_a_sentence_end(buf, m)
        if verdict is None:                    # an "I." / "a." at the end of the buffer: wait for more text
            break
        if not verdict:
            end = m.end()
            break
    if first:
        for c in CLAUSE_RE.finditer(buf):
            if end is not None and c.end() >= end:
                break
            if c.start() + 1 >= EARLY_MIN_CHARS:
                return buf[:c.start() + 1].strip(), buf[c.end():]
    if end is not None:
        return buf[:end].strip(), buf[end:]
    if len(buf) > MAX_RUN_CHARS:
        comma, space = buf.rfind(", "), buf.rfind(" ")
        if comma > MIN_CUT and comma > len(buf) // 2:     # a late comma gives the most natural break
            return buf[:comma + 1].strip(), buf[comma + 2:]
        if space > MIN_CUT:
            return buf[:space].strip(), buf[space + 1:]
    return None


def clean_text(text):
    text = EMOJI.sub("", re.sub(r"[*_~`#<>\[\]]", "", text))
    return re.sub(r"\s+", " ", text).strip()


def looks_garbled(text):
    return bool(re.search(r"(.{5,})(\s*\1){2,}", text))   # Whisper loops on noise


def decode_frame(data_url):
    """Return JPEG bytes from a 'data:image/jpeg;base64,...' string, or None if it is missing or not a sane JPEG."""
    prefix = "data:image/jpeg;base64,"
    if not VISION or not isinstance(data_url, str) or not data_url.startswith(prefix):
        return None
    if len(data_url) > MAX_FRAME_BYTES * 4 // 3 + len(prefix):
        print("[vision] frame too large, ignored", file=sys.stderr)
        return None
    try:
        raw = base64.b64decode(data_url[len(prefix):], validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if raw[:2] == b"\xff\xd8" else None      # JPEG files start with FF D8


# ── Speech to text ───────────────────────────────────────────────────────────
@app.post("/transcribe")
def transcribe():
    f = request.files.get("audio")
    if not f:
        return jsonify(error="No audio received."), 400
    t0 = time.time()
    suffix = ".mp4" if "mp4" in (f.mimetype or "") else ".webm"   # Safari records mp4; needs ffmpeg
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp)
    try:
        with stt_lock:
            result = mlx_whisper.transcribe(
                tmp.name, path_or_hf_repo=WHISPER_MODEL, language="en",
                condition_on_previous_text=False)
    except Exception as e:
        print(f"[stt] error: {e}", file=sys.stderr)
        return jsonify(error="Transcription failed. Is ffmpeg installed?"), 500
    finally:
        os.remove(tmp.name)

    text = result["text"].strip()
    segments = result.get("segments") or []
    if segments and all(s.get("no_speech_prob", 0) > 0.6 for s in segments):
        text = ""
    if looks_garbled(text):
        text = ""
    ms = int((time.time() - t0) * 1000)
    print(f"[stt] {ms} ms: {text!r}")
    return jsonify(text=text, stt_ms=ms)


# ── Text to speech ───────────────────────────────────────────────────────────
def tts_worker(turn, q):
    """Turns queued sentences into WAV chunks, in order, while the LLM keeps generating."""
    n = 0
    while True:
        sentence = q.get()
        if sentence is None:
            break
        sentence = clean_text(sentence)
        if turn.cancel.is_set() or not re.search(r"\w", sentence):
            continue
        try:
            t0 = time.time()
            with tts_lock:
                samples, rate = kokoro.create(sentence, voice=VOICE, speed=VOICE_SPEED, lang=VOICE_LANG)
            wav = io.BytesIO()
            sf.write(wav, samples, rate, format="WAV", subtype="PCM_16")
            print(f"[tts] {time.time() - t0:.2f}s for {len(sentence)} chars")
            socketio.emit("tts_chunk", {"turn": turn.id, "seq": n, "text": sentence,
                                        "wav": wav.getvalue()}, to=turn.sid)
            n += 1
        except Exception as e:
            print(f"[tts] error: {e}", file=sys.stderr)
    socketio.emit("turn_end", {"turn": turn.id, "chunks": n}, to=turn.sid)


# ── Avatar state and tools ───────────────────────────────────────────────────
# Same convention as Jai World's facingAngle: radians, 0 = facing the camera, positive = turned toward her left,
# so a right turn subtracts. The browser is the source of truth; every chat message carries its current angle.
def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def is_facing_camera(angle):
    return abs(wrap_angle(angle)) <= FACING_TOLERANCE


def parse_angle(state):
    try:
        a = float((state or {}).get("facingAngle", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return a if math.isfinite(a) else 0.0


def build_status_line(facing_angle):
    """The line prefixed to every user message. Deliberately just facing or not: getting back to the camera is
    the turn_to_face_camera tool's job, so the model never has to work out a direction or an angle."""
    return f"[status: facing_camera={is_facing_camera(facing_angle)}]"


def describe_facing(angle):
    """Plain-words description of where she ended up, returned from rotate so the model isn't flying blind
    afterwards (the status line is only built once per user message). 'Your right' is her own right."""
    a = wrap_angle(angle)
    d = abs(math.degrees(a))
    if d < 5:
        return "You are facing the camera."
    if d > 170:
        return "You are facing directly away from the camera."
    side = "left" if a > 0 else "right"
    if is_facing_camera(a):
        return f"You are turned about {d:.0f} degrees to your {side}, but still roughly facing the camera."
    return f"You are turned {d:.0f} degrees to your {side}, away from the camera, so you are not facing it."


def request_action(turn, payload, timeout=ACTION_ACK_TIMEOUT_S):
    """Send an action to the browser and block until it acknowledges, like Jai World's dispatch_move_and_wait.
    Returns (ack, status): status is 'ok', 'cancelled' (the user hit Stop) or 'timeout'."""
    action_id = uuid.uuid4().hex[:8]
    entry = {"event": threading.Event(), "sid": turn.sid, "ack": None}
    with pending_lock:
        pending_actions[action_id] = entry
    try:
        socketio.emit("avatar_action", {"id": action_id, **payload}, to=turn.sid)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if entry["event"].wait(0.1):
                return entry["ack"], "ok"
            if turn.cancel.is_set():
                return None, "cancelled"
        return None, "timeout"
    finally:
        with pending_lock:
            pending_actions.pop(action_id, None)


def no_ack_result(status):
    if status == "cancelled":
        return {"ok": False, "error": "Interrupted by the user before the avatar finished."}
    return {"ok": False, "error": (
        f"The browser did not confirm within {ACTION_ACK_TIMEOUT_S:.0f}s, so the avatar may be disconnected or "
        "stuck. Don't assume the action happened.")}


def build_tools(turn, state):
    """Tools for one turn. `sim` is a logical copy of the avatar's facing angle, seeded from the browser's state
    and updated from the browser's confirmations, so later tool calls in the same turn see consistent state."""
    sim = {"facingAngle": parse_angle(state)}

    def wave(_params):
        if not is_facing_camera(sim["facingAngle"]):
            return {"ok": False, "error": "Can't wave while facing away from the camera. Call turn_to_face_camera first."}
        ack, status = request_action(turn, {"type": "wave"})
        if status != "ok":
            return no_ack_result(status)
        if not ack.get("started"):
            return {"ok": False, "error": "Couldn't start waving: the avatar is busy with another gesture or isn't ready."}
        # The wave itself plays out alongside speech; only the start is confirmed.
        return {"ok": True, "message": "Waving."}

    def rotate(params):
        degrees = params.get("degrees")
        if degrees is None:
            return {"ok": False, "error": "Missing required parameter 'degrees'."}
        try:
            degrees = float(degrees)
        except (TypeError, ValueError):
            return {"ok": False, "error": f"Invalid 'degrees' value: {params.get('degrees')!r}."}
        if not math.isfinite(degrees) or abs(degrees) > 720:
            return {"ok": False, "error": "'degrees' must be between -720 and 720."}
        # Blocks until the browser reports the turn has actually finished, so nothing is spoken mid-turn.
        ack, status = request_action(turn, {"type": "rotate", "degrees": degrees})
        if status != "ok":
            return no_ack_result(status)
        angle = ack.get("facingAngle")
        if not isinstance(angle, (int, float)) or not math.isfinite(angle):
            return {"ok": False, "error": "The avatar isn't ready (no model is loaded in the browser)."}
        sim["facingAngle"] = wrap_angle(angle)
        if degrees == 0:
            desc = "Rotated 0 degrees (no change)."
        else:
            desc = f"Rotated {abs(degrees):.0f} degrees to the {'right' if degrees > 0 else 'left'}, in place."
        return {"ok": True, "message": f"{desc} {describe_facing(sim['facingAngle'])}"}

    def turn_to_face_camera(_params):
        # No angle from the model: the browser reads her live heading when this runs and takes the short way round.
        before = sim["facingAngle"]
        ack, status = request_action(turn, {"type": "face_camera"})
        if status != "ok":
            return no_ack_result(status)
        angle = ack.get("facingAngle")
        if not isinstance(angle, (int, float)) or not math.isfinite(angle):
            return {"ok": False, "error": "The avatar isn't ready (no model is loaded in the browser)."}
        sim["facingAngle"] = wrap_angle(angle)
        if abs(wrap_angle(before)) < math.radians(2):
            return {"ok": True, "message": "Already facing the camera."}
        return {"ok": True, "message": "Turned to face the camera. You are facing the camera."}

    def self_observation(_params):
        ack, status = request_action(turn, {"type": "self_observation"})
        if status != "ok":
            return no_ack_result(status)
        raw = decode_frame(ack.get("image"))
        if raw is None:
            return {"ok": False, "error": "Couldn't take the picture: the avatar isn't ready, or the image was invalid."}
        turn.selfies.append(raw)
        print(f"[vision] selfie taken, {len(raw) // 1024} KB")
        return {"ok": True, "message": ("Picture taken. It appears in the next message: one image of you, Maya, with four "
                                        f"labelled views. {VIEWS_EXPLAINED} It is NOT a picture of the user.")}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "wave",
                "description": "Make Maya wave a hand, e.g. to greet the user. Only works while facing the camera.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "rotate",
                "description": (
                    "Rotate Maya in place, without moving its position, by a relative "
                    "angle in degrees. Positive degrees turn right, negative degrees turn "
                    "left. Use degrees=180 to turn around and face the opposite direction. "
                    "Use it for 'turn around', 'spin around', or 'turn 90 degrees left/right' style "
                    "requests. To get back to facing the camera, use turn_to_face_camera instead. "
                    "Returns once the turn has finished."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "degrees": {
                            "type": "number",
                            "description": (
                                "Relative rotation amount in degrees. Positive = turn right, "
                                "negative = turn left. E.g. 180 to turn around, -90 to turn "
                                "a quarter turn left."
                            ),
                        },
                    },
                    "required": ["degrees"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "turn_to_face_camera",
                "description": (
                    "Turn Maya in place to face the camera (the user) again, whatever direction she is "
                    "currently facing. Takes no arguments. Use this whenever the status says "
                    "facing_camera=False and you want to talk to the user. Returns once the turn has finished."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
    ]
    handlers = {"wave": wave, "rotate": rotate, "turn_to_face_camera": turn_to_face_camera}
    if VISION:      # the picture goes to the model as an image, so it needs a vision model
        handlers["self_observation"] = self_observation
        tools.append({
            "type": "function",
            "function": {
                "name": "self_observation",
                "description": (
                    "Observe yourself: take a picture of Maya as she currently appears in the window and look at "
                    "it, like a mirror. Takes no arguments. Use it when you want to check your appearance, see "
                    "what you look like, see what you are wearing, check your body position or which way you are "
                    "facing, or check whether a gesture or turn looked right. Also use it when the user asks how "
                    "you look or asks for a selfie. The picture arrives in the next message as one image with four "
                    "labelled views: your front, side and back (full body, head to toe) and the user's view (upper "
                    "body, what the user sees on screen)."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        })
    return tools, handlers


# ── Reply pipeline ───────────────────────────────────────────────────────────
def run_turn(turn, user_text, frame=None, state=None):
    """Serialised per connection: a stopped turn finishes unwinding (so its history is well formed) before the
    next one starts."""
    with hist_lock:
        lock = turn_locks.setdefault(turn.sid, threading.Lock())
    with lock:
        if turn.cancel.is_set():        # replaced by an even newer message while waiting
            return
        _run_turn(turn, user_text, frame, state if isinstance(state, dict) else {})


def _run_turn(turn, user_text, frame, state):
    sid = turn.sid
    emit = lambda event, **data: socketio.emit(event, {"turn": turn.id, **data}, to=sid)
    status_line = build_status_line(parse_angle(state))
    tools, dispatch = build_tools(turn, state)

    with hist_lock:
        history = histories.get(sid)
        if history is None:
            history = histories[sid] = [{"role": "system", "content": SYSTEM_PROMPT + (VISION_NOTE + SELFIE_NOTE if VISION else "")}]
        history.append({"role": "user", "content": f"{status_line}\n{user_text}"})
        # The camera frame follows the Jai World look_around pattern: it is its own image-bearing user message,
        # and only one is ever live. The previous one is neutered in place (text swapped, image removed) whether
        # a new frame replaces it or this turn has none (camera off), so the model never sees an old picture.
        old = resident_images.pop(sid, None)
        if old is not None:
            old["content"] = "(earlier camera frame, no longer available)"
            old.pop("images", None)
        old_selfie = resident_selfies.pop(sid, None)
        if old_selfie is not None:
            old_selfie["content"] = "(earlier picture of yourself, no longer available)"
            old_selfie.pop("images", None)
        if frame:
            image_msg = {"role": "user", "images": [frame], "content": (
                "(Image attached from the user's camera: what it showed just as they finished speaking. "
                "It is the user's side of the screen, not yours.)")}
            history.append(image_msg)
            resident_images[sid] = image_msg
            print(f"[vision] frame attached, {len(frame) // 1024} KB")

    q = queue.Queue()
    socketio.start_background_task(tts_worker, turn, q)
    emit("turn_start")
    t0, first, buf = time.time(), True, ""
    first_chunk = True      # the first spoken chunk may end early, at a comma (see pop_sentence)
    spoken_any = False

    def speak_pending():
        nonlocal buf
        if buf.strip() and not turn.cancel.is_set():
            q.put(buf)
        buf = ""

    try:
        for iteration in range(MAX_ITERATIONS):
            with hist_lock:
                messages_snapshot = list(history)   # snapshot: the request is long-running, don't hold the lock
            text_content, tool_calls = "", []
            stream = ollama.chat(model=LLM_MODEL, messages=messages_snapshot, tools=tools, stream=True,
                                 think=False, options=LLM_OPTIONS, keep_alive=KEEP_ALIVE)
            try:
                for chunk in stream:
                    if turn.cancel.is_set():
                        break
                    msg = chunk.get("message", {}) or {}
                    if msg.get("tool_calls"):
                        tool_calls.extend(msg["tool_calls"])
                    token = msg.get("content") or ""
                    if not token:
                        continue
                    if first:
                        first = False
                        print(f"[llm] first token {time.time() - t0:.2f}s")
                    if not text_content and spoken_any and not token[:1].isspace():
                        emit("llm_token", token=" ")    # keep text from separate rounds from running together
                    text_content += token
                    buf += token
                    spoken_any = True
                    emit("llm_token", token=token)
                    while (popped := pop_sentence(buf, first=first_chunk)):
                        sentence, buf = popped
                        first_chunk = False
                        q.put(sentence)
            finally:
                try:
                    stream.close()      # closing the connection makes Ollama stop generating
                except Exception:
                    pass

            if turn.cancel.is_set():
                # Stopped mid-round. A round with tool calls is dropped whole (it was never added to history, so
                # nothing is left dangling); a cut-short spoken reply is kept, as before.
                if text_content.strip() and not tool_calls:
                    with hist_lock:
                        history.append({"role": "assistant", "content": text_content.strip()})
                break

            if tool_calls:
                speak_pending()     # don't let a half-finished sentence run into the next round's text
                first_chunk = False
                with hist_lock:
                    history.append({"role": "assistant", "content": text_content, "tool_calls": tool_calls})
                for call in tool_calls:
                    name = call["function"]["name"]
                    args = call["function"].get("arguments") or {}
                    if turn.cancel.is_set():
                        result = {"ok": False, "error": "Interrupted by the user before this ran."}
                    elif name not in dispatch:
                        result = {"ok": False, "error": f"Unknown tool '{name}'"}
                    else:
                        try:
                            result = dispatch[name](args)
                        except Exception as e:  # keep the loop alive on tool errors
                            result = {"ok": False, "error": str(e)}
                    print(f"[tool] {name}({args}) -> {result}")
                    with hist_lock:
                        history.append({"role": "tool", "content": str(result)})
                with hist_lock:     # pictures from self_observation go after every tool result; only the newest stays live
                    for raw in turn.selfies:
                        prev = resident_selfies.pop(sid, None)
                        if prev is not None:
                            prev["content"] = "(earlier picture of yourself, no longer available)"
                            prev.pop("images", None)
                        msg = {"role": "user", "images": [raw], "content": (
                            "(Image attached: the picture you just took with self_observation. It shows you, Maya, in four "
                            f"labelled views. {VIEWS_EXPLAINED} It is not the user.)")}
                        history.append(msg)
                        resident_selfies[sid] = msg
                turn.selfies.clear()
                if turn.cancel.is_set():    # only ever stop between rounds, after every result is recorded
                    break
                continue    # let the model see the tool results and respond/act again

            speak_pending()
            with hist_lock:
                history.append({"role": "assistant", "content": text_content.strip()})
            break
        else:
            emit("turn_error", message="Reached the maximum number of tool-call steps for this turn.")
    except Exception as e:
        print(f"[llm] error: {e}", file=sys.stderr)
        hint = (f" If the camera is on, {LLM_MODEL} may not accept images: turn the camera off, or start with VISION=0."
                if frame else "")
        emit("turn_error", message=f"Language model error. Is Ollama running with {LLM_MODEL}?{hint}")
    finally:
        q.put(None)


@socketio.on("chat_message")
def on_chat(data):
    text = (data.get("text") or "").strip()
    if not text:
        return
    sid = request.sid
    if sid in turns:
        turns[sid].cancel.set()
    turn = turns[sid] = Turn(sid)
    run_turn(turn, text, decode_frame(data.get("image")), data.get("state"))


@socketio.on("action_done")
def on_action_done(data):
    """The browser confirming an avatar action (see request_action). Only the connection that was asked can answer."""
    data = data if isinstance(data, dict) else {}
    with pending_lock:
        entry = pending_actions.get(data.get("id"))
    if entry and entry["sid"] == request.sid:
        entry["ack"] = data
        entry["event"].set()


@socketio.on("stop_generation")
def on_stop():
    if request.sid in turns:
        turns[request.sid].cancel.set()


@socketio.on("speak_test")
def on_speak_test(data):
    """Speak the given text straight through Kokoro, no LLM and no chat history (used by the test panel)."""
    text = clean_text((data.get("text") or "")[:500])
    if not text:
        return
    sid = request.sid
    if sid in turns:
        turns[sid].cancel.set()
    turn = turns[sid] = Turn(sid)
    socketio.emit("turn_start", {"turn": turn.id, "test": True}, to=sid)
    q = queue.Queue()
    socketio.start_background_task(tts_worker, turn, q)
    buf, first_chunk = text + " ", True    # pop_sentence wants whitespace after the final full stop
    while (popped := pop_sentence(buf, first=first_chunk)):
        sentence, buf = popped
        first_chunk = False
        q.put(sentence)
    if buf.strip():
        q.put(buf)
    q.put(None)


@socketio.on("reset_chat")
def on_reset():
    """Start a new conversation: stop the current reply and forget the history (the system prompt is rebuilt next turn)."""
    sid = request.sid
    turn = turns.get(sid)
    if turn:
        turn.cancel.set()
    with hist_lock:
        lock = turn_locks.setdefault(sid, threading.Lock())
    with lock:      # wait for a stopped turn to finish unwinding so it can't write into the new history
        with hist_lock:
            histories.pop(sid, None)
            resident_images.pop(sid, None)
            resident_selfies.pop(sid, None)


@socketio.on("disconnect")
def on_disconnect():
    turn = turns.pop(request.sid, None)
    if turn:
        turn.cancel.set()
    with hist_lock:
        histories.pop(request.sid, None)
        resident_images.pop(request.sid, None)
        resident_selfies.pop(request.sid, None)
        turn_locks.pop(request.sid, None)


# ── Pages ────────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/sio.js")
def sio_js():
    return send_from_directory(HERE, "socket.io.min.js")


@app.get("/vendor/<path:name>")
def vendor(name):
    """Three.js and three-vrm, kept in ./vendor so the page needs no internet (no CDN)."""
    return send_from_directory(os.path.join(HERE, "vendor"), name)


@app.get("/avatar.vrm")
def avatar_vrm():
    """Serves the first .vrm file found in ./vrm-avatar (kai.vrm)."""
    found = sorted(glob.glob(os.path.join(VRM_DIR, "*.vrm")))
    if not found:
        return "Put kai.vrm in the vrm-avatar folder.", 404
    return send_from_directory(VRM_DIR, os.path.basename(found[0]))


# ── Start ────────────────────────────────────────────────────────────────────
def ensure_whisper_model():
    """Make sure the Whisper files are in WHISPER_MODEL, downloading them there on the first run only."""
    have_weights = any(os.path.isfile(os.path.join(WHISPER_MODEL, w)) for w in ("weights.safetensors", "weights.npz"))
    if have_weights and os.path.isfile(os.path.join(WHISPER_MODEL, "config.json")):
        return
    print(f"[init] downloading Whisper ({WHISPER_REPO}) into {WHISPER_MODEL} (This may take a few minutes)...")
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=WHISPER_REPO, local_dir=WHISPER_MODEL)
    except Exception as e:
        sys.exit(f"Could not download the Whisper model: {e}\n"
                 f"Connect to the internet and start the app again, or copy the model files into {WHISPER_MODEL}")


def warm_up():
    """Load every model now so the first real turn isn't slow."""
    ensure_whisper_model()
    print("[init] warming up Whisper...")
    mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=WHISPER_MODEL, language="en")
    print(f"[init] loading {LLM_MODEL} in Ollama...")
    try:
        ollama.generate(model=LLM_MODEL, prompt="", keep_alive=KEEP_ALIVE)
    except Exception as e:
        print(f"[init] could not reach {LLM_MODEL}: {e}\n       Start Ollama and run: ollama pull {LLM_MODEL}",
              file=sys.stderr)


def run_server():
    socketio.run(app, host="127.0.0.1", port=PORT, allow_unsafe_werkzeug=True)


def wait_for_server(timeout=15.0):
    """Block until the Flask server accepts connections, so the window never opens onto a dead page."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


if __name__ == "__main__":
    warm_up()
    # The server runs in a daemon thread: pywebview must own the main thread, and closing the window ends the app.
    threading.Thread(target=run_server, daemon=True).start()
    if not wait_for_server():
        sys.exit(f"Server did not start on port {PORT}.")
    url = f"http://127.0.0.1:{PORT}"
    print(f"[init] ready: {url}")
    webview.create_window("Maya", url, width=1100, height=800, min_size=(640, 480))
    webview.start()
    os._exit(0)     # window closed: stop immediately (cancels any in-flight LLM/TTS work)
