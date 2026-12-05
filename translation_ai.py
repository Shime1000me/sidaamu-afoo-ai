import gradio as gr
import os
import threading
import time
import requests
import spaces
import telebot
import ctranslate2
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

# ==========================================
# 1. CONFIGURATION
# ==========================================
CT2_MODEL_REPO = "Shime1000me/nllb-sidaama-ct2-int8"
CHANNEL_USERNAME = "@hayyo1000"
SPACE_URL = "https://shime1000me-sidaama-translation-ct2.hf.space"

# ==========================================
# 2. DOWNLOAD & LOAD CT2 MODEL
# ==========================================
print("Downloading CTranslate2 model (600 MB)...")
model_path = snapshot_download(repo_id=CT2_MODEL_REPO)
print(f"Model downloaded to: {model_path}")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(CT2_MODEL_REPO)

print("Loading CTranslate2 translator...")
translator = ctranslate2.Translator(model_path, device="cpu")
print("✅ CTranslate2 model loaded!")

# ==========================================
# 3. HELPER FUNCTIONS (Pure CT2)
# ==========================================
def check_safety(text, original_text):
    if not text: return False
    if "ňą" in text: return False
    if text.strip().lower() == original_text.strip().lower(): return False
    words = text.split()
    for i in range(len(words) - 3):
        if words[i] == words[i+1] == words[i+2] == words[i+3]: return False
    orig_words = len(original_text.split())
    trans_words = len(words)
    if orig_words > 4 and trans_words < (orig_words * 0.4): return False
    return True

def translate_en_to_sid_ct2(text):
    tokenizer.src_lang = "eng_Latn"
    tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
    results = translator.translate_batch(
        [tokens], target_prefix=[["gaz_Latn"]], max_decoding_length=128, beam_size=4
    )
    output_tokens = results[0].hypotheses[0]
    if output_tokens[0] == "gaz_Latn":
        output_tokens = output_tokens[1:]
    return tokenizer.decode(tokenizer.convert_tokens_to_ids(output_tokens), skip_special_tokens=True)

# ==========================================
# 4. CHANNEL GATE CHECK
# ==========================================
def is_user_in_channel(user_id):
    try:
        member = bot.get_chat_member(chat_id=CHANNEL_USERNAME, user_id=user_id)
        if member.status in ['left', 'kicked']:
            return False
        return True
    except Exception as e:
        return True

# ==========================================
# 5. TELEGRAM BOT
# ==========================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
bot = telebot.TeleBot(TELEGRAM_TOKEN)

@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    user_id = message.from_user.id
    if not is_user_in_channel(user_id):
        markup = telebot.types.InlineKeyboardMarkup()
        btn_join = telebot.types.InlineKeyboardButton("📢 Join Channel", url="https://t.me/hayyo1000")
        markup.add(btn_join)
        bot.send_message(message.chat.id, "⚠️ Join channel first!", reply_markup=markup)
        return
    bot.send_message(message.chat.id, "🇪🇹 Hawalle keerunni dangi!\n\nIngiliizete afii borro soy. Sidaamu Afiira qole soyemmahena.")

@bot.message_handler(content_types=['text'])
def handle_text(message):
    if message.text.startswith('/'): return
    if not is_user_in_channel(message.from_user.id): return

    text = message.text
    print(f"DEBUG: Received message from user: '{text}'")
    
    print("DEBUG: Sending to CTranslate2...")
    draft_translation = translate_en_to_sid_ct2(text)

    if check_safety(draft_translation, text):
        print("DEBUG: CT2 translation passed QA.")
        bot.send_message(message.chat.id, draft_translation)
    else:
        print("DEBUG: CT2 translation failed QA.")
        # We no longer fallback to Gemini. We just tell the user it failed.
        bot.send_message(message.chat.id, "⚠️ Translation failed to generate a safe output. Please try a different sentence.")

# ==========================================
# 6. THE CRASH PROTECTOR & KEEP-ALIVE
# ==========================================
def run_bot():
    print("Starting Telegram Bot...")
    while True:
        try:
            bot.polling(non_stop=True, timeout=60)
        except Exception as e:
            print(f"Bot crashed: {e}")
            time.sleep(5)

threading.Thread(target=run_bot, daemon=True).start()

def keep_alive():
    while True:
        try:
            r = requests.get(SPACE_URL, timeout=30)
            print(f"Self-ping: {r.status_code}")
        except Exception as e:
            print(f"Self-ping failed: {e}")
        time.sleep(600)

threading.Thread(target=keep_alive, daemon=True).start()

# ==========================================
# 7. LAUNCH (Keeps HF Green)
# ==========================================
@spaces.GPU
def dummy_gpu_function():
    return "GPU check passed"

app = gr.Blocks()
with app:
    gr.Markdown("# Sidaama Translation Bot (Pure CTranslate2)")

app.launch()
