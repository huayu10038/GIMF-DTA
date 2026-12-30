import json
from collections import OrderedDict
import torch
from GraphInput import getDrugMolecularGraph, getTargetMolecularGraph

import argparse
import os
from check_dataset import ROOT, BASE, GEO, raw, check
import re
import numpy as np


def saveDrugGraph(dataset):

    drugs = json.load(open(f'data/{dataset}/drugs.txt'), object_pairs_hook=OrderedDict)
    drug_graph_dict = getDrugMolecularGraph(drugs)
    torch.save(drug_graph_dict, f'data/{dataset}/drug_graph.pt')

def getDrugGraph():
    saveDrugGraph('davis')
    saveDrugGraph('kiba')


def saveTargetGraph(dataset):

    targets = json.load(open(f'data/{dataset}/targets.txt'), object_pairs_hook=OrderedDict)
    target_graph_dict = getTargetMolecularGraph(targets, dataset)
    torch.save(target_graph_dict,f'data/{dataset}/target_graph.pt')

def getTargetGraph():
    saveTargetGraph('davis')
    saveTargetGraph('kiba')


def saveDrugFeature(dataset):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    drugs = json.load(open(f'data/{dataset}/drugs.txt'), object_pairs_hook=OrderedDict)

    # When the sequence length is greater than 512, the pre-trained model cannot handle it
    sequences = []
    long_index = []
    index = 0
    for key, value in drugs.items():

        if len(value) > 512:
            sequences.append(value[:484])
            sequences.append(value[484:])
            long_index.append(index)
            index += 2
        else:
            sequences.append(value)
            index += 1

    drug_model = AutoModelForMaskedLM.from_pretrained("DeepChem/ChemBERTa-77M-MLM").to(device).eval()
    drug_tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")


    atoms_nums = []
    for i in range(len(sequences)):
        seq = sequences[i]
        ids = drug_tokenizer(seq, add_special_tokens=True, padding="longest")

        input_ids = torch.tensor(ids['input_ids'])

        atoms_nums.append(input_ids.shape[0] - 2)

    mid_embedding = []
    drug_embeddings = []
    for i in range((len(sequences) + 1) // 2):
        seq = sequences[i * 2:i * 2 + 2]

        ids = drug_tokenizer(seq, add_special_tokens=True, padding="longest")

        input_ids = torch.tensor(ids['input_ids']).to(device)
        attention_mask = torch.tensor(ids['attention_mask']).to(device)

        with torch.no_grad():
            embedding_repr = drug_model.roberta(input_ids=input_ids, attention_mask=attention_mask)

        for j in range(embedding_repr.last_hidden_state.shape[0]):

            drug_size = atoms_nums[i * 2 + j]
            emb = embedding_repr.last_hidden_state[j][1:drug_size + 1]

            if i * 2 + j in long_index:
                mid_embedding = emb
            elif i * 2 + j - 1 in long_index:
                mid_embedding = torch.concat((mid_embedding, emb), 0)
                drug_embeddings.append(np.array(mid_embedding.mean(dim=0).to('cpu')))
            else:
                drug_embeddings.append(np.array(emb.mean(dim=0).to('cpu')))

    drug_embeddings = np.array(drug_embeddings)
    print('sequence feature acquisition of {0} dataset drugs is complete, The feature dimension is {1}'.format(dataset,drug_embeddings.shape))
    np.save(f'data/{dataset}/drugs_embedding.npy', drug_embeddings)


def getDrugSequenceFeature():
    saveDrugFeature('davis')
    saveDrugFeature('kiba')


def saveTargetFeature(dataset):
    from transformers import T5Tokenizer, T5EncoderModel

    targets = json.load(open(f'data/{dataset}/targets.txt'), object_pairs_hook=OrderedDict)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    sequences_base = []

    for key, value in targets.items():
        sequences_base.append(value)


    tokenizer = T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_half_uniref50-enc', do_lower_case=False)
    model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_base_mt_uniref50").to(device)
    # only GPUs support half-precision currently; if you want to run on CPU use full-precision (not recommended, much slower)
    model.eval()
    if device.type == "cuda":
        model.half()

    # replace all rare/ambiguous amino acids by X and introduce white-space between all amino acids
    sequences = [" ".join(list(re.sub(r"[UZOB]", "X", sequence))) for sequence in sequences_base]

    target_embs = []
    # Avoid padding another protein to P78527's 4,128 residues.
    for i, sequence in enumerate(sequences):
        seq = [sequence]

        # tokenize sequences and pad up to the longest sequence in the batch
        ids = tokenizer(seq, add_special_tokens=True, padding="longest")

        input_ids = torch.tensor(ids['input_ids']).to(device)
        attention_mask = torch.tensor(ids['attention_mask']).to(device)

        with torch.no_grad():
            embedding_repr = model(input_ids=input_ids, attention_mask=attention_mask)

        n = len(sequences_base[i])
        if int(attention_mask.sum()) != n + 1:
            raise ValueError(f"Token length mismatch for protein {i}")
        emb = embedding_repr.last_hidden_state[0, :n]
        target_embs.append(emb.float().mean(dim=0).cpu().numpy())

    target_embs = np.array(target_embs)
    print('sequence feature acquisition of {0} dataset targets is complete, The feature dimension is {1}'.format(dataset,target_embs.shape))
    np.save(f'data/{dataset}/targets_embedding.npy', target_embs)

def getTargetSequenceFeature():
    saveTargetFeature('davis')
    saveTargetFeature('kiba')


def geometry():
    import subprocess
    import sys
    manifest = GEO.parent.parent / "kiba_manifest.tsv"
    tool = [sys.executable, "prepare_protein_structures.py"]
    subprocess.run(tool + ["audit", "--dataset", "kiba", "--output", str(manifest)], check=True)
    subprocess.run(tool + ["download", "--manifest", str(manifest)], check=True)
    subprocess.run([sys.executable, "build_protein_geometry.py", "build", "--dataset", "kiba",
                    "--manifest", str(manifest), "--output", str(GEO)], check=True)


if __name__ == '__main__':
    os.chdir(ROOT)
    jobs = {
        "drug_graph": (BASE / "drug_graph.pt", saveDrugGraph),
        "target_graph": (BASE / "target_graph.pt", saveTargetGraph),
        "drug_embedding": (BASE / "drugs_embedding.npy", saveDrugFeature),
        "target_embedding": (BASE / "targets_embedding.npy", saveTargetFeature),
        "geometry": (GEO, None),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=jobs)
    args = parser.parse_args()
    if args.only not in ("drug_graph", "drug_embedding", "target_embedding"):
        parser.error("Use assemble_masked.py for the missing-structure protocol. See README.md.")
    _, targets = raw()
    for key, (path, builder) in jobs.items():
        if args.only and key != args.only:
            continue
        if path.exists():
            print("Not overwriting", path)
            continue
        if key == "target_graph":
            missing = [str(BASE / subdir / (t + ext)) for t in targets
                       for subdir, ext in (("aln", ".aln"), ("pconsc4", ".npy"))
                       if not (BASE / subdir / (t + ext)).is_file()]
            if missing:
                raise SystemExit("Missing alignment/contact inputs:\n" + "\n".join(missing))
        if builder is None:
            geometry()
        else:
            builder("kiba")
    if not args.only:
        check()
