"""Copy the additive player and CSV files into the supplied course Unity project."""
from pathlib import Path
import argparse
import shutil

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('unity_project',type=Path)
    args=parser.parse_args()
    root=args.unity_project.resolve()
    if not (root/'Assets/Scenes/BlazePose.unity').is_file():
        raise SystemExit('Choose the course UnityProject containing Assets/Scenes/BlazePose.unity')
    source=Path(__file__).resolve().parent
    for relative in ('AttentionBlazePosePlayer.cs','Editor/AttentionCenterSetup.cs'):
        target=root/'Assets/Attention'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/relative,target)
    target=root/'Assets/StreamingAssets/AttentionCenter'
    target.mkdir(parents=True,exist_ok=True)
    for name in ('attention_raw.csv','attention_target.csv','attention_bonus.csv','attention_continuous.csv','continuous_quality.csv','playback_timing.csv'):
        shutil.copy2(source.parent/'results'/name,target/name)
    print('Installed. In Unity choose Tools > Attention > Prepare Center Composite and Play.')
    print('Original BlazePose scene is preserved; AttentionCenterBlazePose is saved separately.')

if __name__=='__main__': main()
