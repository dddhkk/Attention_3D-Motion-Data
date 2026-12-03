using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

// Plays the exported coordinates without silently filtering them a second time.
// Attach to the course BlazePose scene via Tools > Attention > Prepare and Play.
public class AttentionBlazePosePlayer : MonoBehaviour
{
    public float sourceFps = 60000f / 1001f;
    public bool playing = true;
    public int stage = 3;
    public float speed = 1f;
    public bool matchGapSpeed = true;
    public string dataFolder = "AttentionFull";
    public bool isComposite = false;
    public BlazeDataExtraction courseActor;
    Vector3[][][] sequences;
    Transform[] joints;
    LineRenderer[] bones;
    double cursor;
    int frame;
    string failure;
    Renderer[] avatarRenderers;
    bool missing;
    int[] provenance;
    bool[] handoff;
    double[] displayTimes;
    float[] sourceRates;
    Material poseMaterial;
    readonly Vector3[] blendedPose = new Vector3[33];
    readonly string[] titles = { "Raw", "Height corrected", "Smoothed + height", "Continuous" };
    readonly string[] files = { "attention_raw.csv", "attention_target.csv", "attention_bonus.csv", "attention_continuous.csv" };
    static readonly int[,] edges = {
        {0,1},{1,2},{2,3},{3,7},{0,4},{4,5},{5,6},{6,8},{9,10},
        {11,12},{11,13},{13,15},{15,17},{15,19},{15,21},{17,19},
        {12,14},{14,16},{16,18},{16,20},{16,22},{18,20},{11,23},{12,24},
        {23,24},{23,25},{24,26},{25,27},{26,28},{27,29},{28,30},
        {29,31},{30,32},{27,31},{28,32}};

    public static Vector3[][] LoadCsv(string path)
    {
        var rows = File.ReadAllLines(path);
        var frames = new SortedDictionary<int, Vector3[]>();
        var seen = new HashSet<string>();
        var counts = new Dictionary<int,int>();
        for (int i=1; i<rows.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(rows[i])) continue;
            var v=rows[i].Split(',');
            if(v.Length!=6) throw new FormatException("Expected 6 columns: " + path);
            int f=int.Parse(v[0], CultureInfo.InvariantCulture), j=int.Parse(v[1], CultureInfo.InvariantCulture);
            if(j<0 || j>=33 || !seen.Add(f+":"+j)) throw new FormatException("Invalid or duplicate joint");
            if(!frames.ContainsKey(f)) { frames[f]=new Vector3[33]; counts[f]=0; }
            float x=ParseNumber(v[2]), y=ParseNumber(v[3]), z=ParseNumber(v[4]);
            if(float.IsInfinity(x)||float.IsInfinity(y)||float.IsInfinity(z)) throw new FormatException("Infinite coordinate");
            frames[f][j]=new Vector3(x,y,z); counts[f]++;
        }
        var result=new Vector3[frames.Count][];
        for(int f=0; f<result.Length; f++)
        {
            if(!frames.ContainsKey(f)||counts[f]!=33) throw new FormatException("Missing frame/joint");
            int finite=0;
            foreach(var p in frames[f]) if(!float.IsNaN(p.x)&&!float.IsNaN(p.y)&&!float.IsNaN(p.z)) finite++;
            if(finite!=0 && finite!=33) throw new FormatException("Partially missing frame");
            result[f]=frames[f];
        }
        if(result.Length==0) throw new FormatException("Empty motion file");
        return result;
    }
    static float ParseNumber(string v) { return v.Trim().Equals("nan",StringComparison.OrdinalIgnoreCase)?float.NaN:float.Parse(v,CultureInfo.InvariantCulture); }

    void Start()
    {
        try
        {
            sequences=new Vector3[4][][];
            for(int s=0;s<4;s++) sequences[s]=LoadCsv(Path.Combine(Application.streamingAssetsPath,dataFolder,files[s]));
            if(sequences[0].Length!=sequences[1].Length || sequences[0].Length!=sequences[2].Length) throw new FormatException("Stage lengths differ");
            if(sequences[3].Length!=sequences[0].Length) throw new FormatException("Continuous length differs");
            provenance=new int[sequences[0].Length];
            handoff=new bool[provenance.Length];
            var quality=File.ReadAllLines(Path.Combine(Application.streamingAssetsPath,dataFolder,"continuous_quality.csv"));
            for(int i=1;i<quality.Length;i++) { var v=quality[i].Split(',');int f=int.Parse(v[0]); provenance[f]=int.Parse(v[2]);handoff[f]=v.Length>4 && v[4]=="1"; }
            displayTimes=new double[sequences[0].Length]; sourceRates=new float[displayTimes.Length];
            var timing=File.ReadAllLines(Path.Combine(Application.streamingAssetsPath,dataFolder,"playback_timing.csv"));
            if(timing.Length!=displayTimes.Length+1) throw new FormatException("Timing length differs");
            for(int i=1;i<timing.Length;i++)
            {
                var v=timing[i].Split(','); int f=int.Parse(v[0]);
                if(f!=i-1) throw new FormatException("Timing frame order differs");
                displayTimes[f]=double.Parse(v[2],CultureInfo.InvariantCulture);
                sourceRates[f]=float.Parse(v[3],CultureInfo.InvariantCulture);
                if(f>0 && displayTimes[f]<=displayTimes[f-1]) throw new FormatException("Timing must increase");
            }
            if(courseActor==null) courseActor=FindObjectOfType<BlazeDataExtraction>();
            if(courseActor!=null)
            {
                courseActor.enabled=false; // Avoid the course FixedUpdate's hardcoded 30 Hz playback.
                courseActor.b_play=false;
                courseActor.skel_build_bp=ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
                if(courseActor.Character!=null)
                {
                    avatarRenderers=courseActor.Character.GetComponentsInChildren<Renderer>();
                    var animator=courseActor.Character.GetComponentInChildren<Animator>();
                    if(animator!=null && animator.isHuman) { animator.enabled=false; courseActor.skel_build_bp.BuildHumanoidMapping(courseActor.Character,animator); }
                    else courseActor.skel_build_bp.BuildMapping(courseActor.Character);
                    courseActor.CaptureRestPose(courseActor.skel_build_bp);
                }
            }
            var mat=new Material(Shader.Find("Unlit/Color")); poseMaterial=mat; mat.color=new Color(.12f,.8f,1f);
            joints=new Transform[33];
            for(int j=0;j<33;j++)
            {
                var obj=GameObject.CreatePrimitive(PrimitiveType.Sphere); obj.name="Attention_joint_"+j;
                obj.transform.SetParent(transform); obj.transform.localScale=Vector3.one*.1f;
                obj.GetComponent<Renderer>().sharedMaterial=mat; Destroy(obj.GetComponent<Collider>()); joints[j]=obj.transform;
            }
            bones=new LineRenderer[edges.GetLength(0)];
            for(int b=0;b<bones.Length;b++)
            {
                var obj=new GameObject("Attention_bone_"+b); obj.transform.SetParent(transform);
                var line=obj.AddComponent<LineRenderer>(); line.sharedMaterial=mat; line.positionCount=2;
                line.startWidth=line.endWidth=.045f; bones[b]=line;
            }
            ApplyFrame();
            Debug.Log("Attention: loaded "+sequences[0].Length+" frames, 33 joints, "+sourceFps+" fps; no extra smoothing.");
        }
        catch(Exception e) { failure=e.Message; playing=false; Debug.LogException(e); }
    }
    void Update()
    {
        if(failure!=null || sequences==null) return;
        if(playing)
        {
            double elapsed=Time.unscaledDeltaTime*speed;
            if(stage==3 && matchGapSpeed)
                cursor=FrameAtTime(displayTimes,TimeAtFrame(displayTimes,cursor)+elapsed);
            else cursor=Math.Min(cursor+elapsed*sourceFps,sequences[0].Length-1);
            if(cursor>=sequences[0].Length-1) playing=false;
        }
        frame=(int)cursor;
        ApplyFrame();
    }
    public static double TimeAtFrame(double[] times, double position)
    {
        int i=Math.Min((int)position,times.Length-1), next=Math.Min(i+1,times.Length-1);
        return times[i]+(times[next]-times[i])*(position-i);
    }
    public static double FrameAtTime(double[] times, double time)
    {
        if(time<=times[0]) return 0;
        if(time>=times[times.Length-1]) return times.Length-1;
        int index=Array.BinarySearch(times,time);
        if(index>=0) return index;
        int next=~index, previous=next-1;
        return previous+(time-times[previous])/(times[next]-times[previous]);
    }
    void ApplyFrame()
    {
        Vector3[] pose=sequences[stage][frame];
        int next=Math.Min(frame+1,sequences[stage].Length-1);
        if(!float.IsNaN(pose[0].x) && !float.IsNaN(sequences[stage][next][0].x))
        {
            for(int j=0;j<33;j++) blendedPose[j]=Vector3.Lerp(pose[j],sequences[stage][next][j],(float)(cursor-frame));
            pose=blendedPose;
        }
        if(poseMaterial!=null) poseMaterial.color=new Color(.12f,.8f,1f);
        missing=float.IsNaN(pose[0].x);
        foreach(var joint in joints) joint.gameObject.SetActive(!missing);
        foreach(var bone in bones) bone.enabled=!missing;
        if(avatarRenderers!=null) foreach(var renderer in avatarRenderers) renderer.enabled=!missing;
        if(courseActor!=null && courseActor.Character!=null) courseActor.Character.DrawSkeleton=!missing;
        if(missing) return; // Never hold or fabricate the previous person's pose.
        // Same rigid axis convention as the supplied Unity character: (-x, y, -z).
        // Skeleton is displayed beside the avatar; this offset is visualization only.
        float scale=courseActor!=null ? courseActor.human_size_scale : 5f;
        for(int j=0;j<33;j++) joints[j].position=new Vector3(-pose[j].x,pose[j].y,-pose[j].z)*scale+new Vector3(-6,0,0);
        for(int b=0;b<bones.Length;b++) { bones[b].SetPosition(0,joints[edges[b,0]].position); bones[b].SetPosition(1,joints[edges[b,1]].position); }
        if(courseActor!=null && courseActor.Character!=null) courseActor.UpdateBlazePose(courseActor.skel_build_bp,pose);
    }
    void OnGUI()
    {
        GUI.matrix=Matrix4x4.Scale(Vector3.one*(Screen.width/1280f));
        GUI.skin.label.fontSize=16; GUI.skin.button.fontSize=15;
        GUILayout.BeginArea(new Rect(14,14,540,285),GUI.skin.box);
        GUILayout.Label(isComposite?"BlazePose | CENTER COMPOSITE / UNIFIED BODY":"BlazePose | Attention | FULL VIDEO / ONE PERSON");
        if(failure!=null) { GUILayout.Label(failure); GUILayout.EndArea(); return; }
        GUILayout.Label("0-180.08 s / 33 joints / 59.94 fps");
        stage=GUILayout.Toolbar(stage,titles);
        GUILayout.BeginHorizontal();
        if(GUILayout.Button(playing?"Pause":"Play")) playing=!playing;
        if(GUILayout.Button("Restart")) cursor=0;
        if(GUILayout.Button("0.5x")) speed=.5f;
        if(GUILayout.Button("1x")) speed=1f;
        if(GUILayout.Button("PNG")) SaveScreenshot();
        GUILayout.EndHorizontal();
        if(sequences!=null)
        {
            GUILayout.Label("Frame "+(frame+1)+" / "+sequences[0].Length+" | source "+(frame/sourceFps).ToString("F3")+" s");
            float seek=GUILayout.HorizontalSlider((float)cursor,0,sequences[0].Length-1);
            if(Math.Abs(seek-(float)cursor)>.5f) cursor=seek;
        }
        if(stage==3 && provenance!=null)
        {
            matchGapSpeed=GUILayout.Toggle(matchGapSpeed,"Match gap motion speed (shorter playback)");
            GUILayout.Label(matchGapSpeed?"Gap source rate: "+sourceRates[frame].ToString("F2")+"x | normal frames: 1x":"Source sync: 180.08 s / constant 1x");
            string[] labels={"DISPLAY: accepted input + smoothing","DISPLAY: short gap interpolated","DISPLAY: long gap estimated transition","OUTRO: last pose held"};
            GUILayout.Label(handoff[frame]?"PERFORMER HANDOFF: smooth bone rotation":labels[provenance[frame]]);
            GUILayout.Label("Filled motion is NOT recovered choreography.");
        }
        else GUILayout.Label(missing?"MISSING / UNCERTAIN: no invented 3D pose":"Course avatar + extracted 33 landmarks");
        GUILayout.Label("Raw is hip-relative; corrected feet are at Y=0.");
        GUILayout.EndArea();
    }
    public void SaveScreenshot()
    {
        string folder=Path.GetFullPath(Path.Combine(Application.dataPath,"../AttentionCaptures"));
        Directory.CreateDirectory(folder);
        string path=Path.Combine(folder,"blazepose_"+frame+".png");
        ScreenCapture.CaptureScreenshot(path);
        Debug.Log("BlazePose screenshot: "+path);
    }
}
