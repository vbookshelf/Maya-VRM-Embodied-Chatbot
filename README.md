# Maya VRM Embodied Chatbot
Maya is a local, AI-powered 3D VRM avatar chatbot. She supports lip-sync, moves on her own (blinks, waves, turns), sees you through your camera, and she can see herself. She can also wave and turn when asked. The code can be modified to include more movements and facial expressions.

<br>

<img src="images/maya1.gif" alt="Demo of the app in action" height="500" />
<p>Demo</p>

<br>

<img src="images/image1.png" alt="App screenshot" height="500">
<p>Minimalist UI</p>

<br>

- A MacOS folder based Flask app that runs offline, on the desktop.
- Powered by Qwen3.5-9b (4 bit) served using Ollama.
- Supports voice chat, lip-sync, video-call-style camera vision, and self observation.
- Interactive - ask Maya to do things like wave, turn to the side, face the camera etc.
- Maya can see herself. She knows what she looks like and what she is wearing.
- Actions are executed via tool calling.
- Code can be modified using vibe coding - pass index.html and app.py to an LLM.

## Tech stack
Python (Flask + Flask-SocketIO + pywebview) · MLX Whisper (STT) · Ollama/Qwen (LLM) · Kokoro (TTS) · Three.js + three-vrm (avatar) · vanilla HTML/CSS/JS with the Web Audio API

## System requirements
- M-Series Mac with 16GB RAM
- Free space: 3.5GB

## How to run this app
```

You need to have the following installed:
- UV package manager
- Ollama with the qwen3.5:9b model downloaded
- ffmpeg (Terminal: brew install ffmpeg)

- Download the project folder and unzip
- Ensure that Ollama is running.
- Cd into the maya-vrm-embodied-chatbot-v1.0 folder
- Type this command into the terminal to launch the app:
  uv run app.py

- Kokoro, Whisper and other requirements will be automatically downloaded.
- The app will open in a window.
- Close the window to shut down the app.

```

## Avatar tools

During a conversation, the language model can call these tools to control Maya's avatar in the app window. Each tool waits for the browser to confirm the action before returning, so Maya doesn't start speaking mid-turn.

| Tool | Arguments | What it does |
|------|-----------|--------------|
| `wave` | none | Makes Maya wave. Only works while she is facing the camera. |
| `rotate` | `degrees` (number, -720 to 720) | Turns Maya in place by a relative angle. Positive turns right, negative turns left, and `180` turns around. Used only when the user asks for a turn. |
| `turn_to_face_camera` | none | Turns Maya back to face the camera from whatever direction she is facing, taking the shorter way round. |
| `self_observation` | none | Takes a picture of how Maya currently looks in the window and shows it to the model, like a mirror. The image has four labelled views: front, side, back (full body) and the user's view (upper body). |

## How this works

### What is a vrm character?

A vrm character is a 3D virtual avatar saved in a universal file format (.vrm) that can be easily moved and used across different games, virtual reality platforms, and streaming software.

Think of it like an MP3 file for 3D models. Just as an MP3 plays on any audio device, a VRM file standardizes a character's skeleton, facial expressions, and textures so you don't have to rebuild, re-texture, or re-rig the avatar every time you switch to a new virtual world.

I like to think of a vrm character as a robot that exposes an API - you can use code to move the joints and limbs.

Pre-built vrm characters can be downloaded from the web. The character used in this app was downloaded from vtubeme.com:<br>
https://vtubeme.com/free-vrm-avatars

### STT and TTS
Whisper is used to convert the user's voice into text. Kokoro is used to convert text into speech. To reduce latency, the TTS system converts sentence by sentence into speech, instead of waiting for the full response before text conversion begins. It also splits early at a comma for the first chunk, which helps latency.

### Lip sync
The audio output goes through a "sound meter" before reaching the speakers. The avatar checks that meter for two things: how loud the sound is and whether the sound is low-pitched or high-pitched. Louder sound means the mouth opens wider. Low-pitched sounds make a rounded "oh" mouth, high-pitched sounds make a wide "ee" mouth. Everything in between makes an "ah" mouth. The movement is smoothed out so it doesn't twitch. It's in sync and looks okay, but it isn't natural.

### Video chat
When video chat is enabled, a webcam photo is sent with every user message. The model only sees a single image, not a video feed.

### How does Maya see herself?
She can call a tool that takes photos of herself from 4 directions. These four images are combined into one collage image before being sent to the model. The collage image appears on screen when captured. Note that, when asked about what she is wearing, the model sometimes hallucinates instead of calling the tool. You can tell it to use the tool.


## Notes
- The model sometimes misses tool calls e.g. when told to wave it may send a wave emoji instead of using the "wave" tool.
- The model is not very good at casual conversation.
- Latency can be high especially during video chat. This will depend on the speed of your computer.
- The first response may take longer because the model needs to load.
- You can add more tools to create additional avatar movements and expressions e.g. sad, angry, etc.
- There's no long term memory. The context is deleted when the chat is reset.
- Pywebview wraps the app in a native desktop window instead of opening it in your browser.
- The model sometimes hallucinates instead of using the tools. Using a more intelligent model may solve this.
- To reduce latency, the Ollama max context size is set at 8192. Camera frames and selfies are kept live in history only until the next turn, which is a useful detail to mention.
- Ollama will automatically start to remove old messages from the chat history when the context exceeds 8192. You can change this by implementing custom memory management into the code.
- To try a new a avatar simply replace the kai.vrm avatar that's in the vrm-avatar folder. No other code changes are needed.
- If something is not working, please look at the error messages in the terminal window.

<br>

## Improvements you can make
This app is experimental and has room for a lot of improvement:
- Use a model that's better at casual chat.
- To reduce latency, run on a faster mac or use a model served via API.
- Add more actions and expressions.
- Change the vrm avatar. You can download other avatars or get Claude Opus to create a vrm avatar. Claude is able to download and run Blender in its sandbox.<br>
https://vtubeme.com/free-vrm-avatars
- Change the system message to include more info about the user and their interests.
- Add long term memory and context compaction.

<br>

## References

- Jai World - VRM 3D Embodied AI<br>
https://huggingface.co/datasets/vbookshelf/Jai-World-VRM-3D-Embodied-AI
- Free VTuber Models<br>
https://vtubeme.com/free-vrm-avatars
- Mixamo vrm Characters<br>
https://github.com/vbookshelf/mixamo-vrm-characters

<br>

## Revision History

Version 1.0<br>
3-Dec-2026<br>
First release.

 <br>
 
