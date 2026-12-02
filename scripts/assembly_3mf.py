
import json
import os
from pathlib import Path
from uuid import uuid4
import xml.etree.ElementTree as E
from xml.sax.saxutils import quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

work=Path(os.environ["LABEL_WORK"])
rows=json.loads((work/"labels.json").read_text(encoding="utf-8"))
CORE="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
BAMBU="http://schemas.bambulab.com/package/2021"
OPC="http://schemas.openxmlformats.org/package/2006"
MODEL_REL="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
IDENTITY="1 0 0 0 1 0 0 0 1"
INTRO='<?xml version="1.0" encoding="UTF-8"?>\n'
HEADER=f'<model unit="millimeter" xmlns="{CORE}" xmlns:p="{PROD}" xmlns:BambuStudio="{BAMBU}"'
settings=E.Element("config")
plate=E.Element("plate")
assembly=E.Element("assemble")
ns={"m":CORE}
PROJECT_SETTINGS_ENTRY="Metadata/project_settings.config"
# Bambu Studio otherwise loads only geometry and drops assembly state.
preset_file=Path(__file__).resolve().parents[1]/"assets"/"bambu-a1-project-settings.json"
project_settings=preset_file.read_bytes()
application_version=json.loads(project_settings)["version"]


def metadata(node,key,value):
    E.SubElement(node,"metadata",{"key":key,"value":str(value)})


def relationship(target,id_number):
    return f'<Relationship Target="{target}" Id="r{id_number}" Type="{MODEL_REL}"/>\n'


def transform(anchor):
    return IDENTITY+" "+" ".join(f"{x:.9g}" for x in anchor)


metadata(plate,"plater_id",1)
metadata(plate,"plater_name","Assembly")
metadata(plate,"locked","false")
main=[INTRO,HEADER+' requiredextensions="p">\n',
      f'<metadata name="Application">BambuStudio-{application_version}</metadata>\n',
      '<metadata name="BambuStudio:3mfVersion">1</metadata>\n<resources>\n']
build=[f'<build p:UUID="{uuid4()}">\n']
rels=[INTRO,f'<Relationships xmlns="{OPC}/relationships">\n']
output=work/"assembly.3mf"
with ZipFile(output,"w",ZIP_DEFLATED,compresslevel=4) as archive:
    for row in rows:
        pid=row["id"]
        oid,mid=2*pid,2*pid-1
        name=f'{pid:03d}-{row["machine"]}'
        entry=f"/3D/Objects/object_{pid}.model"
        with np.load(work/f"{pid:03d}.npz") as part:
            v,f,anchor=(part[k] for k in ("vertices","triangles","anchor"))
        assert len(f)==row["new_faces"]
        rels.append(relationship(entry,pid))
        main.append(f'<object id="{oid}" name={quoteattr(name)} type="model" p:UUID="{uuid4()}">'
                    f'<components><component p:path="{entry}" objectid="{mid}" p:UUID="{uuid4()}"'
                    f' transform="{IDENTITY} 0 0 0"/></components></object>\n')
        xf=transform(anchor)
        build.append(f'<item objectid="{oid}" p:UUID="{uuid4()}" transform="{xf}"/>\n')
        obj=E.SubElement(settings,"object",{"id":str(oid)})
        metadata(obj,"name",name)
        metadata(obj,"extruder",1)
        E.SubElement(obj,"metadata",{"face_count":str(len(f))})
        sub=E.SubElement(obj,"part",{"id":str(mid),"subtype":"normal_part","uuid":str(uuid4())})
        metadata(sub,"name",name)
        metadata(sub,"matrix","1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1")
        inst=E.SubElement(plate,"model_instance")
        for key,value in (("object_id",oid),("instance_id",0),("identify_id",10000+pid)):
            metadata(inst,key,value)
        E.SubElement(assembly,"assemble_item",{"object_id":str(oid),"instance_id":"0","transform":xf,"offset":"0 0 0"})
        verts="".join(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>\n' for x,y,z in v)
        faces="".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a,b,c in f)
        archive.writestr(entry[1:],
                         INTRO+HEADER+f'><resources><object id="{mid}" p:UUID="{uuid4()}" type="model">'
                         f'<mesh><vertices>\n{verts}</vertices><triangles>\n{faces}</triangles></mesh>'
                         '</object></resources><build/></model>')
    settings.append(plate)
    settings.append(assembly)
    archive.writestr("3D/3dmodel.model","".join(main+["</resources>\n"]+build+["</build></model>"]))
    archive.writestr("3D/_rels/3dmodel.model.rels","".join(rels+["</Relationships>"]))
    archive.writestr("_rels/.rels",INTRO+f'<Relationships xmlns="{OPC}/relationships">\n'
                     +relationship("/3D/3dmodel.model",0)+"</Relationships>")
    archive.writestr("[Content_Types].xml",INTRO+f'<Types xmlns="{OPC}/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                     '<Default Extension="config" ContentType="application/xml"/></Types>')
    archive.writestr("Metadata/model_settings.config",E.tostring(settings,encoding="utf-8",xml_declaration=True))
    archive.writestr(PROJECT_SETTINGS_ENTRY,project_settings)

# Confirm that the independently listed objects and their assembly transforms are present in the file.
with ZipFile(output) as archive:
    assert archive.testzip() is None
    assert archive.read(PROJECT_SETTINGS_ENTRY)==project_settings
    model=E.fromstring(archive.read("3D/3dmodel.model"))
    assert model.get("unit")=="millimeter"
    objects=model.findall("m:resources/m:object",ns)
    items=model.findall("m:build/m:item",ns)
    config=E.fromstring(archive.read("Metadata/model_settings.config"))
    placements=config.findall("assemble/assemble_item")
    assert len(objects)==len(items)==len(placements)==len(rows)
    for row,obj,item,placement in zip(rows,objects,items,placements):
        assert obj.get("id")==item.get("objectid")==placement.get("object_id")
        assert item.get("transform")==placement.get("transform")
        assert obj.get("name")==f'{row["id"]:03d}-{row["machine"]}'
        component=obj.find("m:components/m:component",ns)
        path=component.get(f"{{{PROD}}}path").lstrip("/")
        tree=E.fromstring(archive.read(path))
        assert len(tree.findall(".//m:triangle",ns))==row["new_faces"]
print(f"{len(rows)} independent objects in 3MF",flush=True)

