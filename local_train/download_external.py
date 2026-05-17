"""
Download and preprocess lmsys/chatbot_arena_conversations.
Run once: python -m local_train.download_external
"""
import os

PROXY = "http://211.86.152.91:1728"
os.environ["http_proxy"] = PROXY
os.environ["https_proxy"] = PROXY
os.environ["HTTP_PROXY"] = PROXY
os.environ["HTTPS_PROXY"] = PROXY

import pandas as pd
import requests
from huggingface_hub import HfFolder


def download_parquet(output_file: str):
    token = HfFolder.get_token()
    url = (
        "https://huggingface.co/datasets/lmsys/chatbot_arena_conversations"
        "/resolve/main/data/train-00000-of-00001-cced8514c7ed782a.parquet"
    )
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    print(f"Downloading from {url}...")
    r = requests.get(url, headers=headers, stream=True, timeout=120)
    r.raise_for_status()
    total = int(r.headers.get("Content-Length", 0))
    downloaded = 0
    with open(output_file, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"\r  {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)
    print()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "..", "data")
    parquet_path = os.path.join(data_dir, "chatbot_arena_raw.parquet")

    if not os.path.exists(parquet_path):
        download_parquet(parquet_path)
    else:
        print(f"Using cached parquet: {parquet_path}")

    print("Processing...")
    df_raw = pd.read_parquet(parquet_path)
    print(f"Raw dataset size: {len(df_raw)}")

    records = []
    for i, row in df_raw.iterrows():
        conv_a = row["conversation_a"]
        conv_b = row["conversation_b"]

        if len(conv_a) < 2 or len(conv_b) < 2:
            continue

        prompt = conv_a[0]["content"]
        response_a = conv_a[1]["content"]
        response_b = conv_b[1]["content"]

        winner = row["winner"]
        if winner == "model_a":
            label = 0
        elif winner == "model_b":
            label = 1
        else:
            label = 2

        records.append({
            "id": f"ext_{i}",
            "prompt": prompt,
            "response_a": response_a,
            "response_b": response_b,
            "label": label,
        })

    df = pd.DataFrame(records)
    output_path = os.path.join(data_dir, "external_arena.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} samples to {output_path}")
    print(f"Label distribution:\n{df['label'].value_counts()}")


if __name__ == "__main__":
    main()
