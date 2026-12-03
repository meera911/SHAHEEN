#!/usr/bin/env python3
"""Download the pinned SAMA-1B model and apply documented local inference fixes."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]
REVISION = 'cfbce5231ac71f042dee946ca13867a8083fa6c9'
REVISIONS = {'Sunye2311/SAMA_1B': REVISION,
             'Sunye2311/SAMA_4B': 'cc61dba9ad0fe1eb412528ab281ec1b5ff104344',
             'Sunye2311/SAMA_8B': '27839f36cb2111a45beae1047684eb95bacb5b93'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', choices=REVISIONS, default='Sunye2311/SAMA_1B')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--code-only', action='store_true', help='Prepare and validate cached model code without downloading weights')
    args = parser.parse_args()
    args.model = args.model or SDP / '.checkpoints' / args.repo.split('/')[-1]
    revision = REVISIONS[args.repo]
    if not args.code_only and not (args.model / 'model.safetensors').exists():
        from huggingface_hub import snapshot_download
        snapshot_download(args.repo, revision=revision, local_dir=args.model, max_workers=2)
    model = args.model / 'modeling_sa2va_chat_all.py'
    original = args.model / 'modeling_sa2va_chat_all.upstream.py'
    if not original.exists():
        shutil.copy2(model, original)
    source = original.read_text()
    replacements = {
        'from projects.llava_sam2.models.qformer import BertConfig, BertLMHeadModel':
            'from .qformer import BertConfig, BertLMHeadModel',
        'from projects.llava_sam2.models.utils import MaskPooling, MLP':
            'from .sdp_model_utils import MaskPooling, MLP',
        'all_masks = cur_mask[tj].to(image_features.device).to(torch.bfloat16)':
            'all_masks = cur_mask[tj].to(image_features.device).to(image_features.dtype)',
        'single_mask = single_mask.to(torch.bfloat16)':
            'single_mask = single_mask.to(sample_vit_embeds_item.dtype)',
        '        self.to(torch_dtype)':
            '        if not getattr(self, "is_loaded_in_4bit", False):\n            self.to(torch_dtype)',
    }
    for old, new in replacements.items():
        if old not in source:
            raise ValueError(f'Pinned source changed; cannot apply fix: {old}')
        source = source.replace(old, new)
    model.write_text(source)
    project = SDP / 'SAMA/projects/llava_sam2/models'
    shutil.copy2(project / 'qformer.py', args.model / 'qformer.py')
    shutil.copy2(project / 'utils.py', args.model / 'sdp_model_utils.py')
    grounding = args.model / 'sam2.py'
    grounding_original = args.model / 'sam2.upstream.py'
    if not grounding_original.exists():
        shutil.copy2(grounding, grounding_original)
    grounding_source = grounding_original.read_text()
    precision_fixes = grounding_source.count('torch.bfloat16')
    if precision_fixes != 4:
        raise ValueError(f'Pinned SAM2 source changed: expected four BF16 casts, found {precision_fixes}')
    # RTX 2080 Ti has native FP16 support; BF16 autocast is unsupported.
    grounding.write_text(grounding_source.replace('torch.bfloat16', 'torch.float16'))
    provenance = dict(repo=args.repo, revision=revision,
                      upstream_code_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                      patched_code_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      patches=replacements, torch_dtype='float16', flash_attention=False,
                      grounding_runtime=dict(
                          upstream_code_sha256=hashlib.sha256(grounding_original.read_bytes()).hexdigest(),
                          patched_code_sha256=hashlib.sha256(grounding.read_bytes()).hexdigest(),
                          patch='Replace four SAM2 BF16 casts/autocast defaults with FP16 for RTX 2080 Ti'),
                      note='Local inference uses upstream weights without modification.')
    (args.model / 'sdp_runtime.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
