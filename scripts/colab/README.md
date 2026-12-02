# Colab TPU v5e + EC2 L40S

Use [tpu_ec2.ipynb](tpu_ec2.ipynb) for the current deployment. Upload it to Colab,
select a TPU v5e runtime, and follow the numbered cells. The notebook starts the
TPU server, opens a direct outgoing SSH tunnel to EC2, validates both backends,
profiles their latency from the router's location, and compares the baselines,
PROFILE and GAPSHIFT with repeated runs and optional ablations.

Start the EC2 GPU server first using [the EC2 guide](../ec2/README.md). Set
`BRANCH` to a branch containing the new code. If the changes have not been pushed,
upload the local checkout to `/content/hetero-llm-inference` and disable
`UPDATE_REPO`. The notebook never publishes code itself.

Set `MODEL` and `MAX_LEN` to match EC2. Enter the EC2 hostname and SSH username,
and provide a key file in the temporary Colab runtime. The tunnel maps local
`127.0.0.1:8001` to EC2's `127.0.0.1:8000`. Set `SAVE_TO_DRIVE=True` if you want
copies of experiment logs and profiles saved to your Google Drive.

Profiles must be regenerated after changing the model, context range, serving
settings or network path. When switching to long contexts, restart EC2 with the
new limit, restart the TPU, then repeat the backend-check and profiling cells.

The default GAPSHIFT now uses soft capacity pressure, affinity and online latency/cache
feedback. Capacity is read from engine metrics; hardware constants are not needed.
The profiling grid includes 16K for 32K servers and filters lengths that do not fit.
New notebook runs use `_v3_<RUN_ID>` directories. See [the comparison guide](../../docs/gapshift_v3.md)
for an interleaved test of v2/v3 GapShift against CA, LB and PROFILE.
On the course JupyterHub server, keep `SAVE_TO_DRIVE=False`; logs stay in `REPO/logs`.

The model-settings cell prints one UTC `RUN_ID` for each experiment batch. Re-running
cells keeps that ID, and existing batch profiles are preserved. For a fresh batch
in the same kernel, set `RUN_ID = None` and re-run the model-settings cell, profiling
and experiment cells. After a kernel restart, restore the printed ID explicitly
to resume its batch. Use a new batch ID when collecting replacement profiles.
Each TPU server or SSH tunnel launch writes a separate timestamped log and prints
its path. After an EC2 restart, update `EC2_HOST` if its DNS/IP changed and re-run
the connection and backend-check cells.

The previous [tpu_psc_smoke.ipynb](tpu_psc_smoke.ipynb) and its copy under
`colab-tpu-psc/` are historical PSC notebooks. They are retained to reproduce the
November results; use the EC2 notebook for current experiments.
