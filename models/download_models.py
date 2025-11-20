from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -------------------------------------------------------------
# DOWNLOAD generator: google/flan-t5-large
# -------------------------------------------------------------

model_name2 = "google/flan-t5-large"
save_path2 = r"G:\Python AI Projects\Notes-AI\models\flan-t5-large"

print("Downloading generator...")
tok2 = AutoTokenizer.from_pretrained(model_name2)
mod2 = AutoModelForSeq2SeqLM.from_pretrained(model_name2)

tok2.save_pretrained(save_path2)
mod2.save_pretrained(save_path2)

# -------------------------------------------------------------
# DOWNLOAD summarizer: google/pegasus-large
# -------------------------------------------------------------

model_name4 = "google/pegasus-large"
save_path4 = r"G:\Python AI Projects\Notes-AI\models\pegasus-large"

print("Downloading summarizer (Pegasus-Large)... This may take a few minutes...")
tok4 = AutoTokenizer.from_pretrained(model_name4)
mod4 = AutoModelForSeq2SeqLM.from_pretrained(model_name4)

tok4.save_pretrained(save_path4)
mod4.save_pretrained(save_path4)
print("Pegasus-Large downloaded & saved.\n")

print("DONE — Models downloaded & saved locally.")
