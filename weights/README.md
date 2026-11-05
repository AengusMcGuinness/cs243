# Local model weights

Model snapshots live here and are intentionally excluded from Git. Download the
same pinned revisions on the EC2 host when running benchmarks; a local checkout
does not upload model files to EC2.

```sh
hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir weights/Qwen3.5-0.8B
hf download meta-llama/Llama-3.2-1B-Instruct \
  --revision 9213176726f574b556790deb65791e0c5aa438b6 \
  --local-dir weights/Llama-3.2-1B-Instruct
```

Both pinned snapshots above are downloaded locally. The Meta Llama repository
requires accepting its license and having Hugging Face access. Sign in with
`hf auth login` on each machine that downloads it. Do not put access tokens in
Git, Terraform variables, or EC2 user data.

The follow-up experiments also use these complete BF16 snapshots, verified by
matching content fingerprints before and after transfer to EC2:

| Model | Pinned revision | Snapshot fingerprint |
|---|---|---|
| Meta Llama-3.2-3B-Instruct | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | `9501d8c3899af652fcc22ae445a27ec7f66b423e7432955ebef30a687975ae0f` |
| Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `0bd84e14749ca18fa1640bd1b03d05fb5eae04f5e3b986e37be58c1aeeb3bd26` |

Qwen2.5 uses dense attention. Its cache geometry is different from the original
Qwen3.5 hybrid attention/recurrent model; keep those experiment results separate.
