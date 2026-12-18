import os
import pandas as pd


def build_electrode_groups(channels, output):
    electrode_groups = {
        "frontal": "Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8".split(),
        "frontocentral": "FC5 FC3 FC1 FCz FC2 FC4 FC6".split(),
        "central": "C5 C3 C1 Cz C2 C4 C6".split(),
        "temporal": "FT7 FT8 T7 T8 T9 T10 TP7 TP8".split(),
        "centroparietal": "CP5 CP3 CP1 CPz CP2 CP4 CP6".split(),
        "parietal": "P7 P5 P3 P1 Pz P2 P4 P6 P8".split(),
        "posterior": "PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz".split()
    }
    channel_names = [ch.replace(".", "").strip().upper() for ch in channels]
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("Electrode names are duplicated after removing dots.")
    region_indices = {}
    electrode_rows = []
    for region, names in electrode_groups.items():
        indices = [channel_names.index(name.upper()) for name in names if name.upper() in channel_names]
        region_indices[region] = indices
        electrode_rows.extend({"electrode": channels[i], "region": region} for i in indices)
        print(region, ":", len(indices), "electrodes")
    grouped = {i for indices in region_indices.values() for i in indices}
    electrode_rows.extend({"electrode": ch, "region": "not grouped"} for i, ch in enumerate(channels) if i not in grouped)
    pd.DataFrame(electrode_rows).to_csv(os.path.join(output, "electrode_groups.csv"), index=False)
    return region_indices
