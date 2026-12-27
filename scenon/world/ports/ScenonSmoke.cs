// Copy to Assets/Editor in a disposable Unity project. See README.md.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine.SceneManagement;

public static class ScenonSmoke
{
    [Serializable] class Entry {
        public string uid;
        public bool proxy, collision, original;
        public int triangles;
        public string[] palette;
        public float[] low, high;
    }
    [Serializable] class Report { public Entry[] objects; }

    static void Require(bool ok, string msg) {
        if (!ok) throw new InvalidDataException(msg);
    }

    static GameObject Import(string input, string folder, string name) {
        var file = folder + "/" + name + ".fbx";
        File.Copy(Path.Combine(input, name + ".fbx"), file);
        AssetDatabase.ImportAsset(file, ImportAssetOptions.ForceSynchronousImport);
        var importer = (ModelImporter)AssetImporter.GetAtPath(file);
        importer.isReadable = true;
        importer.materialName = ModelImporterMaterialName.BasedOnMaterialName;
        importer.bakeAxisConversion = true;
        importer.importAnimation = false;
        importer.importCameras = false;
        importer.importLights = false;
        importer.preserveHierarchy = true;
        importer.SaveAndReimport();
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(file);
        return (GameObject)PrefabUtility.InstantiatePrefab(model);
    }

    static void CheckRoom(string manifest) {
        var input = Path.GetDirectoryName(manifest);
        var entries = JsonUtility.FromJson<Report>(File.ReadAllText(manifest)).objects;
        var name = "Scenon_" + Guid.NewGuid().ToString("N");
        AssetDatabase.CreateFolder("Assets", name);
        var folder = "Assets/" + name;
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var room = Import(input, folder, "Room");
        var proxies = entries.Any(e => e.proxy) ? Import(input, folder, "Colliders") : null;
        // One scene-wide horizontal convention only. Z-up Blender to Y-up Unity.
        var signs = new List<int>{-1,1};
        var visible = new Dictionary<string,MeshFilter>();
        var hidden = new Dictionary<string,MeshFilter>();
        foreach (var model in new[]{room,proxies}) {
            if (model == null) continue;
            var dict = model == room ? visible : hidden;
            foreach (var mf in model.GetComponentsInChildren<MeshFilter>(true)) dict.Add(mf.name,mf);
        }
        Require(visible.Count + hidden.Count == entries.Length, "Unexpected mesh count");
        foreach (var e in entries) {
            var mf = (e.proxy ? hidden : visible)[e.uid];
            var mesh = mf.sharedMesh;
            Require(mesh.triangles.Length == e.triangles*3, e.uid+" triangles");
            Require(mesh.colors32.Length == mesh.vertexCount, e.uid+" vertex colours");
            var mats = mf.GetComponent<MeshRenderer>().sharedMaterials.Select(m=>m.name);
            Require(new HashSet<string>(mats).SetEquals(e.palette),e.uid+" paint names");
            var points = mesh.vertices.Select(v => mf.transform.TransformPoint(v)).ToArray();
            var bounds = new Bounds(points[0],Vector3.zero);
            foreach (var v in points) bounds.Encapsulate(v);
            signs.RemoveAll(sign=>{
                var a = new Vector3(sign*e.low[0],e.low[2],sign*e.low[1]);
                var b = new Vector3(sign*e.high[0],e.high[2],sign*e.high[1]);
                return (Vector3.Min(a,b)-bounds.min).magnitude>.002f ||
                       (Vector3.Max(a,b)-bounds.max).magnitude>.002f;
            });
            Require(signs.Count>0,e.uid+" inconsistent scale, position or axes");
            if (e.proxy) continue;
            if (e.collision) {
                var target = mf.gameObject.AddComponent<MeshCollider>();
                var src = e.original ? hidden[e.uid] : mf;
                Require(src.transform.localToWorldMatrix == mf.transform.localToWorldMatrix,e.uid+" proxy pose");
                target.sharedMesh = src.sharedMesh;
                Require(target.sharedMesh != null && target.enabled,e.uid+" collider");
            } else Require(!mf.GetComponent<Collider>(),e.uid+" disabled collision");
        }
        if (proxies != null) UnityEngine.Object.DestroyImmediate(proxies);
        Require(EditorSceneManager.SaveScene(scene,folder+"/Room.unity"), "Save failed");
        Debug.Log("SCENON ROOM OK "+input+" "+visible.Count+" "+folder);
    }

    public static void Run() {
        var path = Environment.GetEnvironmentVariable("SCENON_ROOMS");
        var reports = Directory.GetFiles(path,"checks.json",SearchOption.AllDirectories);
        Require(reports.Length>0,"Missing checks.json");
        foreach (var file in reports) CheckRoom(file);
        Debug.Log("SCENON UNITY OK "+reports.Length);
    }
}
