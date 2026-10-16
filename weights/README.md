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

The Qwen snapshot above is downloaded locally. The Meta Llama repository
requires accepting its license and having Hugging Face access; its download is
pending. Sign in with `hf auth login` on the machine that downloads it. Do not
put access tokens in Git, Terraform variables, or EC2 user data.
