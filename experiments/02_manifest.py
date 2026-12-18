import os
import pandas as pd


def load_manifest(folder):
    manifest = os.path.join(folder, "recordings.csv")
    if os.path.isfile(manifest):
        records = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        if not {"path", "subject_id", "group_id"}.issubset(records.columns):
            raise ValueError("recordings.csv needs path, subject_id and group_id.")
        if records.empty:
            raise ValueError("No supported EEG recordings found. MAT/CSV signals need their own layout/units described.")
        if (records[["path", "subject_id", "group_id"]] == "").any().any():
            raise ValueError("Every recording needs a path, true identity and group ID.")
        return records

    rows = []
    for root, directories, filenames in os.walk(folder):
        for d in directories.copy():
            if d in ["Lib", "site-packages", ".git", "__pycache__"]:
                directories.remove(d)
        for filename in sorted(filenames):
            if filename.lower().endswith((".edf", ".bdf", ".fif", ".fif.gz", ".set", ".vhdr", ".cnt", ".gdf")):
                path = os.path.join(root, filename)
                file_id = os.path.splitext(filename)[0]

                looks_like_srr = (
                    len(file_id) >= 5
                    and file_id[0] == "S"
                    and file_id[1:4].isdigit()
                    and file_id[4] == "R"
                )
                if looks_like_srr:
                    subject_id = file_id[:4]
                else:
                    subject_id = input(f"True subject ID for {filename}: ").strip()

                group_id = input(
                    f"Session/group ID for {filename} (Enter if this is an independent recording): "
                ).strip() or file_id

                rows.append({"path": os.path.abspath(path),
                             "subject_id": subject_id,
                             "group_id": group_id})
    records = pd.DataFrame(rows, columns=["path", "subject_id", "group_id"])
    if records.empty:
        raise ValueError("No supported EEG recordings found. MAT/CSV signals need their own layout/units described.")
    if (records[["path", "subject_id", "group_id"]] == "").any().any():
        raise ValueError("Every recording needs a path, true identity and group ID.")
    return records
