"""Run CPU-compatible COLMAP sparse SfM on a permitted local photo set.

COLMAP is an external dependency, not bundled. This code selects CPU flag
names from installed help to accommodate older and newer COLMAP versions.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np


def data_lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def model_metrics(directory):
    image_file = directory/"images.txt"
    # COLMAP writes one image metadata line followed by one points line
    # (which may be empty); the comments are not records.
    lines = [line for line in image_file.read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    if len(lines)%2:
        raise ValueError(f"Unexpected image record count in {image_file}")
    image_names=[lines[i].split(maxsplit=9)[9] for i in range(0,len(lines),2)]
    rows=[line.split() for line in data_lines(directory/"points3D.txt")]
    errors=np.asarray([float(row[7]) for row in rows])
    return {"registered_images": len(image_names), "points_3d":len(rows),
            "median_point_reprojection_error_px":float(np.median(errors)) if len(errors) else None,
            "mean_point_reprojection_error_px":float(errors.mean()) if len(errors) else None,
            "registered_image_names":image_names}


def cpu_flag(help_text, candidates):
    for candidate in candidates:
        if candidate in help_text:
            return candidate
    raise RuntimeError("Installed COLMAP does not advertise an expected CPU flag; inspect command help")


def run(images, output, executable="colmap"):
    images=images.resolve()
    output=output.resolve()
    if not images.is_dir():
        raise ValueError("Image directory does not exist")
    available=[p for p in images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png"}]
    if len(available)<3:
        raise ValueError("At least three JPEG/PNG images are required; use 30–60 for a real capture")
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing results are never overwritten")
    if not shutil.which(executable) and not Path(executable).is_file():
        raise FileNotFoundError("COLMAP executable not found; supply --colmap /path/to/colmap")
    output.mkdir(parents=True)
    sparse=output/"sparse"
    sparse.mkdir()
    db=output/"database.db"
    with (output/"commands.log").open("w",encoding="utf-8") as log:
        def execute(command):
            args=[executable,*map(str,command)]
            log.write(json.dumps(args)+"\n")
            log.flush()
            subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)
        def help_text(command):
            result=subprocess.run([executable,command,"-h"],stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,check=False)
            return result.stdout
        feature=cpu_flag(help_text("feature_extractor"),("--FeatureExtraction.use_gpu","--SiftExtraction.use_gpu"))
        matcher=cpu_flag(help_text("exhaustive_matcher"),("--FeatureMatching.use_gpu","--SiftMatching.use_gpu"))
        execute(["feature_extractor","--database_path",db,"--image_path",images,
                 "--ImageReader.single_camera","1",feature,"0"])
        execute(["exhaustive_matcher","--database_path",db,matcher,"0"])
        execute(["mapper","--database_path",db,"--image_path",images,"--output_path",sparse])
        models=[]
        for model in sorted(sparse.iterdir()):
            if not model.is_dir() or not (model/"cameras.bin").is_file():
                continue
            dest=output/"text_models"/model.name
            dest.mkdir(parents=True)
            execute(["model_converter","--input_path",model,"--output_path",dest,"--output_type","TXT"])
            metrics=model_metrics(dest)
            metrics["model"]=model.name
            metrics["registration_fraction"]=metrics["registered_images"]/len(available)
            models.append(metrics)
    if not models:
        raise RuntimeError("No reconstructed sparse model; inspect commands.log and image overlap")
    models.sort(key=lambda m:(m["registered_images"],m["points_3d"]),reverse=True)
    report={"input_image_count":len(available),"selected_model":models[0]["model"],"models":models,
            "limitations":"Reprojection error is not absolute 3D dimensional accuracy; scale is unknown without a reference."}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--colmap",default="colmap")
    args=parser.parse_args()
    run(args.images,args.out,args.colmap)

if __name__=="__main__":
    main()
