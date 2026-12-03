using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

[InitializeOnLoad]
public static class AttentionCenterSetup
{
    static AttentionCenterSetup() { EditorApplication.update += CheckRequest; }
    static void CheckRequest()
    {
        if(EditorApplication.isCompiling || EditorApplication.isUpdating || EditorApplication.isPlayingOrWillChangePlaymode) return;
        string flag=Path.Combine(Application.dataPath,"../attention_center_prepare.request");
        if(!File.Exists(flag)) return;
        File.Delete(flag); PrepareAndPlay();
    }
    [MenuItem("Tools/Attention/Prepare Center Composite and Play")]
    public static void PrepareAndPlay()
    {
        if(EditorApplication.isPlaying) return;
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var scene=EditorSceneManager.OpenScene("Assets/Scenes/BlazePose.unity");
        var player=Object.FindObjectOfType<AttentionBlazePosePlayer>();
        if(player==null) player=new GameObject("Attention Playback").AddComponent<AttentionBlazePosePlayer>();
        player.stage=3;
        player.dataFolder="AttentionCenter"; player.isComposite=true;
        player.matchGapSpeed=true;
        player.courseActor=Object.FindObjectOfType<BlazeDataExtraction>();
        if(player.courseActor!=null) { player.courseActor.enabled=false; player.courseActor.b_play=false; }
        // The course room/capsule helpers can occlude the main camera. Preserve the
        // rigged character and replace only the visualization environment in this copy.
        var character=player.courseActor!=null ? player.courseActor.Character : null;
        foreach(var renderer in Object.FindObjectsOfType<Renderer>())
            if(character==null || !renderer.transform.IsChildOf(character.transform)) renderer.enabled=false;
        var ground=GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.name="Attention Ground Y0"; ground.transform.localScale=Vector3.one*4;
        var groundMat=new Material(Shader.Find("Standard")); groundMat.color=new Color(.19f,.23f,.29f);
        ground.GetComponent<Renderer>().sharedMaterial=groundMat;
        var cam=Camera.main;
        if(cam!=null)
        {
            cam.clearFlags=CameraClearFlags.SolidColor; cam.backgroundColor=new Color(.065f,.085f,.12f);
            cam.transform.position=new Vector3(-3,4.5f,15);
            cam.transform.LookAt(new Vector3(-3,3,0));
            cam.fieldOfView=50;
            cam.nearClipPlane=.05f; cam.farClipPlane=300;
        }
        EditorSceneManager.SaveScene(scene,"Assets/Scenes/AttentionCenterBlazePose.unity");
        EditorSceneManager.playModeStartScene=AssetDatabase.LoadAssetAtPath<SceneAsset>("Assets/Scenes/AttentionCenterBlazePose.unity");
        Selection.activeGameObject=player.gameObject;
        EditorApplication.isPlaying=true;
    }
}
