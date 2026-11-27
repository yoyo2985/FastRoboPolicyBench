"""Compose verified batch10 recordings; never rerun policies or alter sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def layout(count):
    if count < 1:
        raise ValueError('No eligible recordings')
    columns = min(4, count)
    return columns, math.ceil(count / columns)


def discover(root, seed):
    candidates = sorted((root / 'baselines').glob('*')) + [
        root / name for name in ('mip_c8_nfe2', 'flow_c8_nfe10',
                                 'psd_c8_nfe1', 'mf_c8_nfe1')]
    accepted, skipped = [], []
    for directory in candidates:
        try:
            parity_path = directory / 'media_parity_numerical.json'
            parity = read_json(parity_path)
            if parity.get('status') != 'VERIFIED' or parity.get('behavior_equal') is not True:
                raise ValueError('numerical behavior parity not VERIFIED')
            summary_path = directory / 'statistics' / 'summary.json'
            summary = read_json(summary_path)
            if summary.get('rollout_batch') != 10 or summary.get('episodes') != 10:
                raise ValueError('statistics are not batch10 / ten episodes')
            if summary.get('status') not in ('DONE', 'VERIFIED'):
                raise ValueError('statistics incomplete')
            episodes = read_json(directory / 'statistics' / 'episodes.json')
            episode = next(row for row in episodes if int(row['seed']) == seed)
            video = directory / 'media' / f'seed_{seed}.mp4'
            if not video.is_file():
                raise ValueError('scene recording missing')
            accepted.append(dict(directory=str(directory.resolve()), video=str(video.resolve()),
                                 summary=summary, episode=episode,
                                 parity=str(parity_path.resolve()),
                                 summary_path=str(summary_path.resolve())))
        except (OSError, ValueError, KeyError, StopIteration) as error:
            skipped.append(dict(directory=str(directory), reason=str(error) or 'seed not recorded'))
    return accepted, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=13600000)
    parser.add_argument('--tile-size', type=int, default=320)
    parser.add_argument('--max-mb', type=float, default=20)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args(argv)
    if args.self_test:
        assert layout(1) == (1, 1) and layout(5) == (4, 2) and layout(9) == (4, 3)
        try:
            layout(0)
        except ValueError:
            pass
        else:
            raise AssertionError('empty layout accepted')
        print('layout self-test passed')
        return 0
    sources, skipped = discover(args.root, args.seed)
    if args.dry_run:
        print(json.dumps(dict(eligible=sources, skipped=skipped), indent=2))
        return 0
    if not sources:
        parser.error('No parity-verified real videos; no artifact generated')
    if args.output.suffix.lower() != '.mp4' or args.tile_size < 128 or args.max_mb <= 0:
        parser.error('Require .mp4 output, tile-size >=128, positive max-mb')
    cover = args.output.with_suffix('.png')
    manifest = args.output.with_suffix('.json')
    if any(path.exists() for path in (args.output, cover, manifest)):
        parser.error('Output or sidecar already exists; choose a new name')
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    columns, rows = layout(len(sources))
    size, header, footer = args.tile_size, 62, 26
    width, height = columns * size, rows * (size + header + footer)
    # H.264 requires even dimensions. Tile defaults also align with macroblocks.
    width += width % 2
    height += height % 2
    readers, states = [], []
    try:
        for source in sources:
            reader = imageio.get_reader(source['video'], format='FFMPEG')
            readers.append(reader)
            meta = reader.get_meta_data()
            if abs(float(meta['fps']) - 10) > 0.01:
                raise ValueError(f"Expected native 10fps: {source['video']}")
            states.append(dict(last=None, ended=False, frames=0))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Bound codec budget using duration metadata, preserving native 10fps.
        duration = max(float(r.get_meta_data().get('duration', 30)) for r in readers)
        bitrate = max(64, int(args.max_mb * 1_000_000 * 8 * .85 / max(duration, .1) / 1000))
        try:font=ImageFont.truetype('arial.ttf',14)
        except OSError:font=ImageFont.load_default()
        frame_index = 0
        with imageio.get_writer(args.output, format='FFMPEG', fps=10, codec='libx264',
                                bitrate=f'{bitrate}k', macro_block_size=1,
                                ffmpeg_params=['-pix_fmt', 'yuv420p', '-preset', 'medium']) as writer:
            while True:
                advanced = False
                for reader, state in zip(readers, states):
                    if not state['ended']:
                        try:
                            state['last'] = reader.get_next_data()
                            state['frames'] += 1
                            advanced = True
                        except (IndexError, StopIteration):
                            state['ended'] = True
                if not advanced:
                    break
                canvas = Image.new('RGB', (width, height), '#171a22')
                draw = ImageDraw.Draw(canvas)
                for index, (source, state) in enumerate(zip(sources, states)):
                    x, y = (index % columns) * size, (index // columns) * (size + header + footer)
                    summary, episode = source['summary'], source['episode']
                    raw_label=Path(source['directory']).name
                    label={'dp':'DP-100','new12':'New12 / R12','fast20_c8':'Fast DP-20 / C8',
                           'fast20_c2':'Fast DP-20 / C2','step4_3000':'STEP-4 / 3000 updates',
                           'rti':'RTI-DP','mip3k':'MIP-2 / 3000 updates',
                           'mip_c8_nfe2':'MIP-2 / best step 3000',
                           'flow_c8_nfe10':'Flow Matching-10 / best 9000',
                           'psd_c8_nfe1':'PSD-1 / best step 7000',
                           'mf_c8_nfe1':'Mean Flow-1 / best step 4000'}.get(raw_label,raw_label)
                    draw.text((x+6, y+4), label, font=font, fill='white')
                    nfe=summary.get('nfe_per_decision')
                    if nfe is None:nfe=f"{summary.get('nfe_min','?')}-{summary.get('nfe_max','?')}"
                    draw.text((x+6, y+20), f"C{summary.get('action_chunk', '?')}  Success {summary['success_count']}/10  NFE {nfe}", font=font, fill='white')
                    draw.text((x+6, y+36), f"seed {args.seed}  score {float(episode['score']):.4f}", font=font, fill='white')
                    if state['last'] is None:
                        raise ValueError(f"Empty video: {source['video']}")
                    image = Image.fromarray(state['last']).convert('RGB')
                    image.thumbnail((size, size), Image.Resampling.LANCZOS)
                    canvas.paste(image, (x+(size-image.width)//2, y+header+(size-image.height)//2))
                    # Each source frame corresponds to one recorded control state;
                    # use the evaluator's actual steps when declaring termination.
                    steps = episode.get('steps', 'UNKNOWN')
                    completed=state['ended'] or (isinstance(steps,int) and state['frames']>=steps)
                    status = f'ENDED controls={steps}' if completed else f'executed controls={state["frames"]}'
                    draw.text((x+6, y+header+size+5), status, font=font,
                              fill='#ffcf70' if completed else '#b7c9db')
                array = np.asarray(canvas)
                writer.append_data(array)
                if frame_index == 0:
                    canvas.save(cover)
                frame_index += 1
        if not frame_index:
            raise ValueError('No decoded real frames')
        for source, state in zip(sources, states):
            if state['frames']!=source['episode']['steps']:
                raise ValueError('Decoded frame count differs from actual control steps')
            source['decoded_frames'] = state['frames']
            source['video_sha256'] = hashlib.file_digest(open(source['video'], 'rb'), 'sha256').hexdigest()
        result = dict(status='VERIFIED', seed=args.seed, fps=10, speed='native recorded control playback',
                      warning='Animation duration is not measured policy inference latency. Statistics and media were separate runs with verified numerical behavior parity.',
                      layout=dict(columns=columns, rows=rows), frames=frame_index,
                      output=str(args.output.resolve()), cover=str(cover.resolve()),
                      bytes=args.output.stat().st_size, target_max_mb=args.max_mb,
                      within_size_target=args.output.stat().st_size <= args.max_mb*1_000_000,
                      sources=sources, skipped=skipped)
        manifest.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(dict(output=result['output'], sources=len(sources), bytes=result['bytes'])))
        return 0
    finally:
        for reader in readers:
            reader.close()


if __name__ == '__main__':
    raise SystemExit(main())
