"""Drop this project's files into an upstream NAFNet checkout.

    git clone https://github.com/megvii-research/NAFNet.git
    python scripts/install_into_nafnet.py NAFNet

What it does (idempotent):
  * copies nafnet_overlay/basicsr/**  ->  NAFNet/basicsr/**
      - models/archs/NAFNetEBlock_arch.py   (auto-registered by BasicSR)
      - models/losses/charbonnier_loss.py
  * appends ``from .charbonnier_loss import CharbonnierLoss`` to
    NAFNet/basicsr/models/losses/__init__.py so configs can use it
  * copies configs/train/*.yml -> NAFNet/options/train/meme200/
    and   configs/test/*.yml  -> NAFNet/options/test/meme200/
"""

import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOSS_IMPORT = 'from .charbonnier_loss import CharbonnierLoss  # Meme200 project\n'
LOSS_ALL = "__all__.append('CharbonnierLoss')  # Meme200 project\n"


def copy_tree(src, dst):
    for root, _, files in os.walk(src):
        for name in files:
            if name.endswith('.pyc'):
                continue
            s = os.path.join(root, name)
            d = os.path.join(dst, os.path.relpath(s, src))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
            print(f'  copied {os.path.relpath(d, dst)}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('nafnet_dir', help='path to a clone of megvii-research/NAFNet')
    args = p.parse_args()

    nafnet = os.path.abspath(args.nafnet_dir)
    losses_init = os.path.join(nafnet, 'basicsr', 'models', 'losses', '__init__.py')
    if not os.path.isfile(losses_init):
        sys.exit(f'{nafnet} does not look like a NAFNet checkout (missing {losses_init})')

    print('Copying model/loss files ...')
    copy_tree(os.path.join(REPO, 'nafnet_overlay'), nafnet)

    with open(losses_init, encoding='utf-8') as f:
        text = f.read()
    if 'CharbonnierLoss' not in text:
        with open(losses_init, 'a', encoding='utf-8') as f:
            f.write('\n' + LOSS_IMPORT + LOSS_ALL)
        print('  registered CharbonnierLoss in basicsr/models/losses/__init__.py')
    else:
        print('  CharbonnierLoss already registered')

    print('Copying configs ...')
    for split in ('train', 'test'):
        copy_tree(os.path.join(REPO, 'configs', split),
                  os.path.join(nafnet, 'options', split, 'meme200'))
    print('Done.')


if __name__ == '__main__':
    main()
