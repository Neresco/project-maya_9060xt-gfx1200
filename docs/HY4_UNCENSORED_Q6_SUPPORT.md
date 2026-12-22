# Adding Hy4-Flash Uncensored Q6_K support to Project Maya 1.2.35

This documents the work needed to run `heabsy/Hy4-flash-Uncensored-GGUF` Q6_K under
`maya-hy4`, including the repair for the BF16 attention matrices that the engine
refuses. It also records the RX 7600 / 7600 XT (`gfx1102`) classification that
ships alongside it. Use the project's virtual environment for every Python
command (`python` below means `.venv/bin/python`).

## 1. What the engine requires

`maya-hy4` is strict about a few tensor layouts:

- The Engram n-gram table (`per_layer_token_embd.weight`) must be `F8_E4M3`.
  A Q8_0 table from a third-party GGUF is not compatible.
- Attention matrices (`attn_q_a/b`, `attn_k_b`, `attn_kv_a_mqa`, `attn_v_b`,
  `attn_output`, `attn_gate`) must use a ggml block type. BF16 / F16 / F32 / F8
  matrices are rejected with:

  ```text
  maya-hy4: blk.0.: an attention matrix in F32 / BF16 / F16 (maya-hy4 runs ggml's block types there)
  ```

- F32 norms, F32 `indexer.proj.weight`, and a BF16 `output.weight` are fine.
- Routed experts may stay Q6_K; the MTP draft block must be Q3_K.

Do not modify the engine to accept BF16 there: the kernels expect block layouts.

## 2. Inspect the source GGUF

Read the header with the project reader (or any GGUF v3 parser) and list the
tensor types by suffix:

```sh
python - <<'PY'
from tools.hy4.pack_gguf import Gguf
from collections import Counter
p = "/path/to/Hy4-flash-Uncensored-Q6_K-00001-of-00002.gguf"
g = Gguf(p)
c = Counter()
for name, typ, dims, off in g.tensors:
    if name.endswith(("attn_q_a.weight", "attn_q_b.weight", "attn_k_b.weight",
                      "attn_kv_a_mqa.weight", "attn_v_b.weight", "attn_output.weight",
                      "attn_gate.weight")):
        c[typ] += 1
print(c)  # {30: ...} means BF16 matrices need conversion
PY
```

`typ == 30` is BF16, `typ == 43` is F8_E4M3, `typ == 8` is Q8_0.

## 3. Requantize BF16 attention / shared-expert matrices to Q8_0

Use the included repair tool on the trunk shard:

```sh
python tools/hy4/requant_bf16_matrices.py \
  /models/Hy4-flash-Uncensored-Q6_K-00001-of-00002.gguf
```

What it does:

- Selects GGUF v3 tensors with type BF16, rank >= 2 and `dims[0] % 32 == 0`.
- Excludes `output.weight` by default; pass `--keep-output` only if you also
  want to requantize the output head.
- Converts each BF16 block of 32 values into ggml Q8_0: one F16 scale
  (`max(abs(values)) / 127`) followed by 32 signed bytes.
- Rewrites the tensor type and offset fields in the header. GGUF offsets are
  relative to `data_start`; `data_start` is the 32-byte aligned end of the
  header. Because every tensor-info field has a fixed width, the header length
  does not change.
- Writes a `.q8-tmp` file, re-reads and validates the new header, then replaces
  the original. Keep a `.bf16.bak` copy until you have verified the model loads.

For the file used here this converted 555 tensors: about 12.21 GiB became
6.48 GiB. The new size and SHA256 were:

```text
size   129888754816
sha256 663610570af0865e6e41443060d9fcbe01bebaab6a57b6cf43fa83435b5df7ec
```

Update `.maya-verified.json` in the model folder with the new size, mtime,
inode, device and digest so setup accepts the file as verified.

## 4. Supply the compatible support files

The Uncensored release has only the trunk and its own Q8_0 n-gram shard. Take
the three companion files from a known-good Maya Hy4-Flash model:

- `Hy4-Flash-Maya-XS-IQ2_XXS-00002-of-00002.gguf` — the F8_E4M3 Engram table.
- `Hy4-Flash-mtp-Q3_K.gguf` — the MTP draft block.
- `mmproj-Hy4-Flash-Maya-XS.gguf` — the vision tower.

On the same filesystem, hardlink them instead of copying 62 GB again:

```sh
OLD=/home/lunarbuntu/Programming/Maya_Project/Maya-data/models/Hy4-Flash-Maya-L
DST=/home/lunarbuntu/Programming/Maya_Project/Maya-data/models/Hy4-Flash-Uncensored-Q6_K
ln -f "$OLD/Hy4-Flash-Maya-XS-IQ2_XXS-00002-of-00002.gguf" "$DST/"
ln -f "$OLD/Hy4-Flash-mtp-Q3_K.gguf" "$DST/"
ln -f "$OLD/mmproj-Hy4-Flash-Maya-XS.gguf" "$DST/"
```

## 5. Register the quant

Add the quant key everywhere the accepted quant list is enumerated:

- `tools/maya_quants.py`: add `uncensored-q6_k` to the Hy4 quant aliases,
  `HY4_QUANTS` and the Hy4 `QUANT_PLANS`.
- `tools/hy4/download.json`: add an entry with the trunk's real repo/revision,
  size, SHA256, the Maya F8 n-gram file, the MTP block and the mmproj. Use a
  plan close to the dense weight size after requantization:

  ```json
  "plan": {"chunk": 1024, "reserve_gb": 0.75,
           "need_gib": {"4096": 9.97, "8192": 10.26, "32768": 11.12}}
  ```

- `maya.py`: add the key to `--hy4-quant` help and to the error message that
  lists valid quants. Use a separate variable for the source label so an f-string
  does not contain a nested unescaped apostrophe.
- `docs/MODELS.md` and `tools/test_setup_hy4.py` / `tools/test_maya_quants.py`:
  document the quant and update the exact expected lists / plan value.

Keep the original repo/revision (`heabsy/Hy4-flash-Uncensored-GGUF`,
`ffa035abb0ebe7cf4379708374330ffbf4c703c2`) for this quant; otherwise setup
tries to download a different trunk from Maya's repository.

## 6. Rebuild the pack and set up

Whenever the GGUF tensor types or offsets change, rebuild the pack:

```sh
python maya.py --setup --backend hip \
  --model hy4-flash-uncensored-q6_k \
  --model-dir "$DST" \
  --models-dir /home/lunarbuntu/Programming/Maya_Project/Maya-data/models \
  --gpus 0,1,2,3 --host 0.0.0.0 --vram-reserve-mib 896 \
  --context 32768 --drafting on --yes --plain --no-start --repack
```

Then start normally. The generated config already contains the GPU list, host,
port and VRAM reserve, so `./maya.sh` (or
`./run-maya-hy4-flash-uncensored-q6_k.sh`) is enough. To re-run setup each time,
include `--model hy4-flash-uncensored-q6_k` so another model is not selected by
default:

```sh
./maya.sh --gpus 0,1,2,3 --host 0.0.0.0 --vram-reserve-mib 896 \
  --setup --models-dir /home/lunarbuntu/Programming/Maya_Project/Maya-data/models \
  --model hy4-flash-uncensored-q6_k
```

`switch-to-hy4-uncensored.sh` stops whatever Maya server is running and starts
this model. It uses `nohup`, so a terminal attached to the old server may report
"connection refused" when that process is stopped; the new server is separate.

## 7. Verify

```sh
# attention matrices in the pack must all be Q8_0
awk '$1=="t" && $2 ~ /attn_(q_a|q_b|k_b|kv_a_mqa|v_b|output|gate)\.weight$/ {print $3}' \
  "$DST/maya-hy4/tensors.txt" | sort | uniq -c
# expected: 314 Q8_0

# only the output head remains BF16
awk '$1=="t" && $3=="BF16" {print $2}' "$DST/maya-hy4/tensors.txt"
# expected: output.weight

python -m unittest tools.test_setup_hy4 tools.test_maya_quants \
  tools.test_hy4_pack_gguf tools.test_hy4_requant_bf16 \
  tools.test_hip_archs tools.test_maya_hip
curl -sS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8080/
```

The engine should load past `blk.0` and the API should return HTTP 200.

## 8. RX 7600 / 7600 XT (`gfx1102`) note

This branch also accepts `gfx1102` as an experimental, unvalidated HIP target.
The detection change is in `setup.py`; `maya.py` lists it in
`HIP_ARCHS_UNVALIDATED`, help text, warnings and error hints. The documentation
marks RDNA3 as experimental. No hipBLASLt tuning table was added because the
1.2.30 example does not ship one.

## 9. Performance caveat

The 63 GB n-gram table is read page by page from the model disk on every token.
On a spinning disk this makes generation slow even though the model loads
correctly. Use an NVMe SSD for `--models-dir` if low latency matters.
