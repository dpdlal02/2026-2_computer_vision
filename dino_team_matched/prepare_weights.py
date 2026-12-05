"""Download timm's DINOv2 ViT-S/14 weights with TLS verification enabled."""
import hashlib
import json
import ssl
import urllib.request
from pathlib import Path
import certifi
import torch


def main():
    root = Path(__file__).parent
    provenance = json.loads((root/'weights_provenance.json').read_text())
    folder = root/'.cache'; folder.mkdir(exist_ok=True)
    raw = folder/'dinov2_timm.bin'
    if not raw.exists():
        temporary = raw.with_suffix('.partial')
        context = ssl.create_default_context(cafile=certifi.where())
        print('Downloading pretrained DINOv2 weights...', flush=True)
        with urllib.request.urlopen(provenance['source'], context=context, timeout=120) as response, temporary.open('wb') as f:
            while chunk := response.read(1024*1024):
                f.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != provenance['sha256']:
            raise RuntimeError('Weight checksum mismatch; download not installed')
        temporary.replace(raw)
    if hashlib.sha256(raw.read_bytes()).hexdigest() != provenance['sha256']:
        raise RuntimeError('Cached weight checksum mismatch')
    state = torch.load(raw, map_location='cpu', weights_only=True)
    if 'mask_token' in state:
        raise RuntimeError('Unexpected source checkpoint layout')
    state['mask_token'] = torch.zeros(1, 384) # not used for ordinary unmasked inputs
    output = folder/'dinov2_vits14_pretrain.pth'
    torch.save(state, output)
    print(f'Prepared: {output}')


if __name__ == '__main__':
    main()
