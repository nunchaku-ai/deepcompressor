# -*- coding: utf-8 -*-
"""Make MiniMax-H3's denoiser survive being sharded across cards.

The model takes its row indices as forward arguments and uses them twice: once to scatter each
modality into the packed sequence, and once at the end to select each modality's rows back out.
Between those two points sit fifty transformer blocks, so under `device_map` the activations have
moved to whatever card holds the last shard while the indices are still on the card the pipeline
built them on, and `index_select` refuses the pair. Nothing here changes what the model computes;
each index is simply moved to the device of the tensor it indexes.

Upstream bug in a dev build of diffusers, so this is applied to the installed package rather than
carried as a fork. Idempotent: running it twice is a no-op.
"""

import argparse
import pathlib
import sys

SITES = (
    (
        "        hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)\n"
        "        hidden_states = hidden_states.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))\n"
        "        hidden_states = hidden_states.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))\n",
        "        # Sharded across cards, the indices arrive on the device the pipeline built them\n"
        "        # on while the activations are on whichever shard produced them.\n"
        "        text_indices = text_indices.to(hidden_states.device)\n"
        "        video_indices = video_indices.to(hidden_states.device)\n"
        "        audio_indices = audio_indices.to(hidden_states.device)\n"
        "        hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)\n"
        "        hidden_states = hidden_states.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))\n"
        "        hidden_states = hidden_states.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))\n",
    ),
    (
        "        video_output = self.proj_out(hidden_states).index_select(1, video_indices)\n"
        "        audio_output = self.audio_proj_out(hidden_states).index_select(1, audio_indices)\n",
        "        video_projected = self.proj_out(hidden_states)\n"
        "        audio_projected = self.audio_proj_out(hidden_states)\n"
        "        video_output = video_projected.index_select(1, video_indices.to(video_projected.device))\n"
        "        audio_output = audio_projected.index_select(1, audio_indices.to(audio_projected.device))\n",
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffusers-root", required=True)
    args = parser.parse_args()
    path = pathlib.Path(args.diffusers_root) / "models" / "transformers" / "transformer_minimax_h3.py"
    if not path.exists():
        print(f"not found: {path}")
        return 1
    source = path.read_text()
    applied = 0
    for old, new in SITES:
        if new in source:
            continue
        if source.count(old) != 1:
            print(f"cannot place patch: expected exactly one match, found {source.count(old)}")
            return 1
        source = source.replace(old, new)
        applied += 1
    if applied:
        path.write_text(source)
    print(f"h3 device-map patch: {applied} site(s) applied, {len(SITES) - applied} already present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
