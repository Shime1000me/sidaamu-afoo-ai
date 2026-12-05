import gradio as gr
import torch
import librosa
import scipy.io.wavfile
import os
import uuid
import threading
import telebot
import requests
import time
import subprocess
import shutil
import spaces
import urllib.parse
from transformers import AutoProcessor, AutoModelForCTC, VitsModel, AutoTokenizer

# ==========================================
# 1. CONFIGURATION
# ==========================================
SPACE_URL = "https://shime1000me-hayyo-sidaamu-afoo-ai.hf.space"
CHANNEL_USERNAME = "@hayyo1000"

# Track first-time users (in-memory)
first_time_users = set()

# ==========================================
# 2. LOAD MODELS (FORCED CPU)
# ==========================================
print("Loading models...")
device = "cpu"

asr_model_name = "badrex/Ethio-ASR-sidaama"
asr_processor = AutoProcessor.from_pretrained(asr_model_name)
asr_model = AutoModelForCTC.from_pretrained(asr_model_name).to(device)

tts_model_name = "facebook/mms-tts-sid"
tts_model = VitsModel.from_pretrained(tts_model_name).to(device)
tts_tokenizer = AutoTokenizer.from_pretrained(tts_model_name)

print("✅ Models loaded successfully!")

# ==========================================
# 3. AI FUNCTIONS
# ==========================================
def core_transcribe(audio_path):
    safe_wav_path = f"/tmp/{uuid.uuid4().hex}.wav"
    try:
        subprocess.run(
            ["ffmpeg", "-i", audio_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", safe_wav_path, "-y"],
            check=True, capture_output=True
        )
        speech, _ = librosa.load(safe_wav_path, sr=16000)
        inputs = asr_processor(speech, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad(): logits = asr_model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return asr_processor.batch_decode(predicted_ids)[0]
    finally:
        if os.path.exists(safe_wav_path): os.remove(safe_wav_path)

def transcribe(audio_path):
    if audio_path is None: return "Please record or upload audio."
    try:
        text = core_transcribe(audio_path)
        if os.path.exists(audio_path): os.remove(audio_path)
        return text
    except Exception as e: return f"Error: {e}"

def speak(text):
    if not text.strip(): return None
    try:
        inputs = tts_tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad(): output = tts_model(**inputs).waveform
        filepath = f"tts_{uuid.uuid4().hex}.wav"
        scipy.io.wavfile.write(filepath, rate=tts_model.config.sampling_rate, data=output.cpu().numpy().T)
        return filepath
    except Exception as e: return None

# ==========================================
# 4. THE CAPTIONING PIPELINE
# ==========================================
def caption_video(input_video):
    if input_video is None: return None, None, "Please upload a video."
    job_id = uuid.uuid4().hex
    audio_path = f"/tmp/{job_id}.wav"
    srt_path = f"/tmp/{job_id}.srt"
    output_video = f"/tmp/{job_id}_captioned.mp4"
    final_video = f"/tmp/{job_id}_final.mp4"
    final_srt = f"/tmp/{job_id}_final.srt"
    
    try:
        subprocess.run(["ffmpeg", "-i", input_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path, "-y"], check=True, capture_output=True)
        probe_cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "{input_video}"'
        duration = float(subprocess.check_output(probe_cmd, shell=True).decode('utf-8').strip())
        
        transcription = core_transcribe(audio_path)
        
        words = transcription.split()
        word_count = len(words)
        target_chunks = max(1, int(duration / 3))
        chunk_size = max(1, word_count // target_chunks)
        chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, word_count, chunk_size)]
        time_per_chunk = duration / len(chunks)
        
        srt_content = ""
        for i, chunk in enumerate(chunks):
            start = i * time_per_chunk
            end = (i + 1) * time_per_chunk
            def format_time(seconds):
                hrs = int(seconds // 3600); mins = int((seconds % 3600) // 60); secs = int(seconds % 60); ms = int((seconds % 1) * 1000)
                return f"{hrs:02}:{mins:02}:{secs:02},{ms:03}"
            srt_content += f"{i+1}\n{format_time(start)} --> {format_time(end)}\n{chunk}\n\n"

        with open(srt_path, "w", encoding="utf-8") as f: f.write(srt_content)
        
        subprocess.run([
            "ffmpeg", "-i", input_video, 
            "-vf", f"subtitles={srt_path}:force_style='FontSize=16,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,MarginV=20'", 
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", 
            "-c:a", "aac", "-b:a", "128k", output_video, "-y"
        ], check=True, capture_output=True)
        
        shutil.copy(output_video, final_video)
        shutil.copy(srt_path, final_srt)
        return final_video, final_srt, "✅ Captions generated successfully!"
    except Exception as e:
        return None, None, f"❌ Error: {str(e)}"
    finally:
        for f in [audio_path, srt_path, output_video]:
            if os.path.exists(f): os.remove(f)

# ==========================================
# 5. CHANNEL & TYPEWRITER HELPERS
# ==========================================
def is_user_in_channel(user_id):
    try:
        member = bot.get_chat_member(chat_id=CHANNEL_USERNAME, user_id=user_id)
        if member.status in ['left', 'kicked']: return False
        return True
    except Exception as e:
        return True

def send_typewriter_text(chat_id, text, reply_to_id=None):
    msg = bot.send_message(chat_id, "📝 Borro: ", reply_to_message_id=reply_to_id)
    current_text = "📝 Borro: "
    for i in range(0, len(text), 5):
        current_text += text[i:i+5]
        try:
            bot.edit_message_text(chat_id=chat_id, message_id=msg.message_id, text=current_text)
            time.sleep(0.05) 
        except Exception:
            time.sleep(0.2)
            try:
                bot.edit_message_text(chat_id=chat_id, message_id=msg.message_id, text=current_text)
            except Exception:
                pass

# ==========================================
# 6. TELEGRAM BOT
# ==========================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
bot = telebot.TeleBot(TELEGRAM_TOKEN)

@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    bot.reply_to(message, "🇪🇹 Hawalle keerunni dangi!\nSidaamu afii huuro sokke borreessiisie📝\nwoy Sidaamu afii borro sokke coyshiishie🔊\n\n🎬 Sidaamu afii video soy. Borro aanaho xalle(captioned) soyemmohena!\n🎙️ Woy audiote fayle (mp3, wav, m4a) sokke borreessiisie📝.")

@bot.message_handler(content_types=['voice', 'audio', 'document'])
def handle_audio(message):
    user_id = message.from_user.id
    
    # SMART CHANNEL GATE: Let them use it once, then block.
    if user_id not in first_time_users:
        first_time_users.add(user_id)
    else:
        if not is_user_in_channel(user_id):
            markup = telebot.types.InlineKeyboardMarkup()
            markup.add(telebot.types.InlineKeyboardButton("📢 Join Channel", url="https://t.me/hayyo1000"))
            bot.reply_to(message, "⚠️ To continue using the bot, please join the hayyo channel first!\n- Tenne bot horonsirakkira albaanni, haaruri heeriro engensiinseemmota Hayyo channele joine assi!", reply_markup=markup)
            return

    if message.content_type == 'document':
        mime = message.document.mime_type
        if not mime or not mime.startswith('audio'): return
            
    bot.reply_to(message, "🎧 macciishshanni noomma...")
    
    file_id = None
    ext = "ogg"
    if message.content_type == 'voice': file_id = message.voice.file_id
    elif message.content_type == 'audio': 
        file_id = message.audio.file_id
        if message.audio.file_name: ext = message.audio.file_name.split('.')[-1]
    elif message.content_type == 'document': 
        file_id = message.document.file_id
        if message.document.file_name: ext = message.document.file_name.split('.')[-1]

    unique_filename = f"voice_{uuid.uuid4().hex}.{ext}"
    file_info = bot.get_file(file_id)
    downloaded_file = bot.download_file(file_info.file_path)
    with open(unique_filename, 'wb') as new_file: new_file.write(downloaded_file)
    
    try:
        text = core_transcribe(unique_filename)
        send_typewriter_text(message.chat.id, text, message.message_id)
    except Exception as e:
        bot.reply_to(message, f"❌ Error: {e}")
    finally:
        if os.path.exists(unique_filename): os.remove(unique_filename)

@bot.message_handler(content_types=['text'])
def handle_text(message):
    if message.text.startswith('/'): return
    user_id = message.from_user.id
    
    # SMART CHANNEL GATE
    if user_id not in first_time_users:
        first_time_users.add(user_id)
    else:
        if not is_user_in_channel(user_id):
            markup = telebot.types.InlineKeyboardMarkup()
            markup.add(telebot.types.InlineKeyboardButton("📢 Join Channel", url="https://t.me/hayyo1000"))
            bot.reply_to(message, "⚠️ To continue using the bot, please join the hayyo channel first!\n- Tenne bot horonsirakkira albaanni, haaruri heeriro engensiinseemmota Hayyo channele joine assi!", reply_markup=markup)
            return

    bot.reply_to(message, "🎙️ Coyrammoraati...")
    audio_path = speak(message.text)
    if audio_path and os.path.exists(audio_path):
        with open(audio_path, 'rb') as audio: 
            bot.send_audio(message.chat.id, audio, title="Hayyo TTS", performer="Sidaamu Afoo AI")
        os.remove(audio_path)
    else:
        bot.reply_to(message, "❌ Sorry, I could not generate the voice.")

@bot.message_handler(content_types=['video', 'video_note'])
def handle_video(message):
    user_id = message.from_user.id
    
    # SMART CHANNEL GATE
    if user_id not in first_time_users:
        first_time_users.add(user_id)
    else:
        if not is_user_in_channel(user_id):
            markup = telebot.types.InlineKeyboardMarkup()
            markup.add(telebot.types.InlineKeyboardButton("📢 Join Channel", url="https://t.me/hayyo1000"))
            bot.reply_to(message, "⚠️ To continue using the bot, please join the hayyo channel first!", reply_markup=markup)
            return

    bot.reply_to(message, "🎬 Videokki haaroommo. Xa loosanni noommo...")
    file_id = message.video.file_id if message.content_type == 'video' else message.video_note.file_id
    file_info = bot.get_file(file_id)
    downloaded_file = bot.download_file(file_info.file_path)
    video_path = f"/tmp/{uuid.uuid4().hex}.mp4"
    with open(video_path, 'wb') as f: f.write(downloaded_file)
    
    final_video, final_srt, status = caption_video(video_path)
    
    if final_video and os.path.exists(final_video):
        with open(final_video, 'rb') as video:
            bot.send_document(message.chat.id, video, caption="✅ Kuneeti! Videokki loose gudoommo.")
        os.remove(final_video)
        if os.path.exists(final_srt): os.remove(final_srt)
    else:
        bot.reply_to(message, f"❌ Failed: {status}")
    if os.path.exists(video_path): os.remove(video_path)

def run_bot():
    print("Starting Telegram Bot...")
    while True:
        try: bot.polling(non_stop=True, timeout=60)
        except Exception as e: print(f"Bot crashed: {e}"); time.sleep(5)

threading.Thread(target=run_bot, daemon=True).start()

# ==========================================
# 7. KEEP-ALIVE HACK & GRADIO
# ==========================================
def keep_alive():
    while True:
        time.sleep(600)
        try: requests.get(SPACE_URL)
        except: pass

threading.Thread(target=keep_alive, daemon=True).start()

with gr.Blocks(title="Hayyo Sidaamu Afoo AI") as app:
    gr.Markdown("# 🇪🇹 Hayyo Sidaamu Afoo AI")
    with gr.Tab("🎤 Speech & Text"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🎤 Huurotenni borrote widira")
                audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath")
                asr_button = gr.Button("Sidaamu afoo borreessi", variant="primary")
                text_output = gr.Textbox(label="Transcription", lines=4)
                asr_button.click(fn=transcribe, inputs=audio_input, outputs=text_output)
            with gr.Column():
                gr.Markdown("### 🔊 Borrotenni huurote widira")
                text_input = gr.Textbox(label="Sidaamu afoo borreessi", lines=4)
                tts_button = gr.Button("Sidaamu afoo coyri", variant="primary")
                audio_output = gr.Audio(label="Generated Voice")
                tts_button.click(fn=speak, inputs=text_input, outputs=audio_output)
    with gr.Tab("🎬 Video Captions"):
        gr.Markdown("### Upload a Sidaama video to generate captions.")
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Upload Video")
                caption_btn = gr.Button("Generate Sidaama Captions", variant="primary")
                caption_status = gr.Textbox(label="Status", interactive=False)
            with gr.Column():
                video_output = gr.Video(label="Captioned Video")
                srt_output = gr.File(label="Download SRT")
        caption_btn.click(fn=caption_video, inputs=[video_input], outputs=[video_output, srt_output, caption_status])
    gr.Markdown("---")
    gr.Markdown("🔔 Join our Telegram channel: [@hayyo1000](https://t.me/hayyo1000)")

@spaces.GPU
def dummy_gpu_function():
    return "GPU check passed"

app.launch()
