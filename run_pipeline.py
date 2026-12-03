"""Reproduce extraction, post-processing and figures using Python 3.11.

Run with --extract to recompute MediaPipe estimates from the source video.
Without it, reuse the supplied results/raw_dense.npz and metadata.json.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true', help='Run center selection and full-video MediaPipe extraction')
    parser.add_argument('--videos', action='store_true', help='Also render both playback videos')
    args = parser.parse_args()
    (ROOT / 'results').mkdir(exist_ok=True)
    if args.extract:
        needed = ['data/attention_source.mp4', 'data/detections_2d.npz']
    else:
        needed = ['results/raw_dense.npz', 'results/metadata.json']
    missing = [name for name in needed if not (ROOT / name).is_file()]
    if missing:
        parser.error('Missing files: ' + ', '.join(missing) + '. See README.md.')

    def run(name, *extra):
        print('Running ' + name, flush=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts' / name), *extra], cwd=ROOT, check=True)

    if args.extract:
        run('select_center.py')
        run('extract_full.py')
    run('p1_2_process_single.py')
    run('unify_body.py')
    run('make_continuous.py')
    run('make_playback_timing.py')
    run('p1_3_visualize.py', '--figures-only')
    run('verify_center.py')
    if args.videos:
        if not (ROOT / 'results/pose_overlay.mp4').is_file():
            parser.error('Video rendering needs results/pose_overlay.mp4. Use the complete package or --extract.')
        run('render_continuous.py')
        run('render_continuous.py', '--match-speed')
    print('Complete. Results are in ' + str(ROOT / 'results'))


if __name__ == '__main__':
    main()
