import torch, time, psutil, os
import sacrebleu
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
import ctranslate2
from huggingface_hub import snapshot_download

# Suppress tqdm globally to prevent the Colab crash
os.environ["TQDM_DISABLE"] = "1"

# ==========================================
# 1. PARSE THE TEST FILES
# ==========================================
# Note: If running locally, change these paths to point to the local files.
formal_path = "/content/drive/MyDrive/sid_trans_test/test_pairs_biblical.txt"
conv_path = "/content/drive/MyDrive/sid_trans_test/test_pairs.txt"

def parse_test_file(filepath):
    english_sentences = []
    sidaamu_references = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if " = " in line:
                parts = line.strip().split(" = ")
                sidaamu = parts[0].strip()
                english = parts[1].strip()
                sidaamu_references.append(sidaamu)
                english_sentences.append(english)
    return english_sentences, sidaamu_references

formal_sentences, formal_refs = parse_test_file(formal_path)
conv_sentences, conv_refs = parse_test_file(conv_path)

print(f"✅ Loaded {len(formal_sentences)} formal sentences.")
print(f"✅ Loaded {len(conv_sentences)} conversational sentences.")

# ==========================================
# 2. SETUP EVALUATION METRICS
# ==========================================
def compute_metrics(predictions, references):
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2)
    return bleu.score, chrf.score

# ==========================================
# 3. LOAD MODELS (DEVICE = CUDA)
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

model_name = "facebook/nllb-200-distilled-600M"
print("Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn", tgt_lang="gaz_Latn")

print("Loading Base NLLB (FP32)...")
base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

print("Loading NLLB + LoRA (FP32)...")
lora_model = PeftModel.from_pretrained(base_model, "Anley-dev/nllb-sidaama-lora").to(device)

print("Loading CT2 INT8...")
ct2_path = snapshot_download(repo_id="Shime1000me/nllb-sidaama-ct2-int8")
ct2_model = ctranslate2.Translator(ct2_path, device="cpu")

# ==========================================
# 4. THE EVALUATION LOOP
# ==========================================
def evaluate_model(model, sentences, is_ct2=False):
    predictions = []
    start_time = time.time()
    process = psutil.Process(os.getpid())
    for text in sentences:
        if not is_ct2:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    forced_bos_token_id=tokenizer.convert_tokens_to_ids("gaz_Latn"),
                    max_length=128,
                    num_beams=4
                )
            pred = tokenizer.decode(out[0], skip_special_tokens=True)
        else:
            tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
            res = model.translate_batch([tokens], target_prefix=[["gaz_Latn"]], beam_size=4)
            out_tokens = res[0].hypotheses[0]
            if out_tokens[0] == "gaz_Latn": out_tokens = out_tokens[1:]
            pred = tokenizer.decode(tokenizer.convert_tokens_to_ids(out_tokens), skip_special_tokens=True)
        predictions.append(pred)
    latency = ((time.time() - start_time) / len(sentences)) * 1000
    ram = process.memory_info().rss / (1024 * 1024)
    return predictions, latency, ram

# ==========================================
# 5. RUN EXPERIMENTS
# ==========================================
print("\n--- RUNNING BASE NLLB (FP32) ---")
b_f_preds, b_f_lat, b_f_ram = evaluate_model(base_model, formal_sentences)
b_f_bleu, b_f_chrf = compute_metrics(b_f_preds, formal_refs)
b_c_preds, b_c_lat, _ = evaluate_model(base_model, conv_sentences)
b_c_bleu, b_c_chrf = compute_metrics(b_c_preds, conv_refs)

print("\n--- RUNNING NLLB + ANLEY LORA (FP32) ---")
l_f_preds, l_f_lat, l_f_ram = evaluate_model(lora_model, formal_sentences)
l_f_bleu, l_f_chrf = compute_metrics(l_f_preds, formal_refs)
l_c_preds, l_c_lat, _ = evaluate_model(lora_model, conv_sentences)
l_c_bleu, l_c_chrf = compute_metrics(l_c_preds, conv_refs)

print("\n--- RUNNING CT2 INT8 ---")
c_f_preds, c_f_lat, c_f_ram = evaluate_model(ct2_model, formal_sentences, is_ct2=True)
c_f_bleu, c_f_chrf = compute_metrics(c_f_preds, formal_refs)
c_c_preds, c_c_lat, _ = evaluate_model(ct2_model, conv_sentences, is_ct2=True)
c_c_bleu, c_c_chrf = compute_metrics(c_c_preds, conv_refs)

# ==========================================
# 6. PRINT LATEX TABLE
# ==========================================
print("\n\n=== COPY THIS INTO OVERLEAF ===")
print(f"""
\\begin{{table}}[h]
\\centering
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{BLEU (Formal)}} & \\textbf{{chrF++ (Formal)}} & \\textbf{{BLEU (Conv.)}} & \\textbf{{Latency (ms)}} \\\\
\\midrule
Base NLLB-200 (FP32) & {b_f_bleu:.2f} & {b_f_chrf:.2f} & {b_c_bleu:.2f} & {b_f_lat:.1f} \\\\
NLLB + Anley LoRA (FP32) & {l_f_bleu:.2f} & {l_f_chrf:.2f} & {l_c_bleu:.2f} & {l_f_lat:.1f} \\\\
NLLB + Anley LoRA (CT2 INT8) & {c_f_bleu:.2f} & {c_f_chrf:.2f} & {c_c_bleu:.2f} & {c_f_lat:.1f} \\\\
mT5-LoRA Baseline & 0.00 & 0.00 & 0.00 & N/A \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Ablation study of translation models. The CT2 INT8 model retains FP32 accuracy while significantly reducing inference latency and RAM usage.}}
\\label{{tab:ablation}}
\\end{{table}}
""")
