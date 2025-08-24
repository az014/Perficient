from extractor import extract_document
from pathlib import Path
import sys
import os
import json
import datetime
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  


sys.path.append(os.path.dirname(__file__))

OUTPUT_DIR = Path("output")
LOG_FILE = OUTPUT_DIR / "logs.txt"

# Ensure output directory exists
OUTPUT_DIR.mkdir(exist_ok=True)

def log_error(message):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")

def save_results(file, texts, pages):
    # Save as .txt
    txt_path = OUTPUT_DIR / (file.stem + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            f.write("\n--- Page/Sheet " + str(pages[i]) + " ---\n")
            f.write(text + "\n")
    
    # Save as JSON (structured)
    json_path = OUTPUT_DIR / (file.stem + ".json")
    data = {
        "file": file.name,
        "pages": [{"page": pages[i], "text": texts[i]} for i in range(len(texts))],
        "extracted_at": datetime.datetime.now().isoformat()
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def main():
    data_dir = Path("data")  
    for file in data_dir.iterdir():
        if file.is_file():
            print("="*50)
            print("File: " + file.name)
            try:
                texts, pages = extract_document(file)
                
                # Save results to disk
                save_results(file, texts, pages)
                
                # Show summary in console
                for i, text in enumerate(texts):
                    print("\n--- Page/Sheet " + str(pages[i]) + " ---")
                    print(text[:300] + ("..." if len(text) > 300 else ""))  
                
            except Exception as e:
                error_msg = "Error processing " + file.name + ": " + str(e)
                print(error_msg)
                log_error(error_msg)
            print("="*50)

if __name__ == "__main__":
    main()
