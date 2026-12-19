import bpy as b, math, random,json,pathlib
from mathutils import Vector
from math import sin,cos,pi
import numpy as np
D=pathlib.Path(__file__).resolve().parent
random.seed(8)
b.ops.wm.read_factory_settings(use_empty=True)
S=b.context.scene
mats={}; items=[]
def mat(c):
 if c in mats:return mats[c]
 m=b.data.materials.new(c);m.use_nodes=True
 bs=m.node_tree.nodes.get('Principled BSDF')
 col=[(int(c[i:i+2],16)/255)**2.2 for i in (0,2,4)]+[1]
 bs.inputs['Base Color'].default_value=col;m.diffuse_color=col
 bs.inputs['Roughness'].default_value=.29 if c in ['157F86','BC2028','E6E5DA'] else .54
 if c=='DAEFF6':
  bs.inputs['Emission Color'].default_value=col;bs.inputs['Emission Strength'].default_value=2
 if c in ['D5AA78','AA7951','BC9068','C59B72']:
  n=m.node_tree.nodes;l=m.node_tree.links
  v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';v.inputs[1].default_value=(2,55,12)
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=3
  ramp=n.new('ShaderNodeValToRGB')
  for e,k in zip(ramp.color_ramp.elements,[.48,1.37]):e.color=[i*k for i in col[:3]]+[1]
  l.new(n.new('ShaderNodeTexCoord').outputs['Object'],v.inputs[0]);l.new(v.outputs[0],noise.inputs[0]);l.new(noise.outputs[0],ramp.inputs[0]);l.new(ramp.outputs[0],bs.inputs['Base Color'])
 mats[c]=m;return m
def finish(c,p,bev=0,smooth=False):
 o=b.context.object;o.name=group+'_'+c;o.location=p;o.data.materials.append(mat(c))
 if bev:
  mod=o.modifiers.new('Soft edges','BEVEL');mod.width=bev;mod.segments=3
  o.modifiers.new('Normals','WEIGHTED_NORMAL')
 if smooth:
  for f in o.data.polygons:f.use_smooth=True
 items.append((o,group,c));return o
def box(p,d,c,r=.002):
 b.ops.mesh.primitive_cube_add(size=1);o=b.context.object;o.scale=d;b.ops.object.transform_apply(location=False,rotation=False,scale=True)
 return finish(c,p,r)
def ball(p,d,c):
 b.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=14,radius=1)
 o=finish(c,p,0,True);o.scale=d;return o
def rod(a,z,r,c,r2=None):
 a,z=Vector(a),Vector(z);v=z-a
 b.ops.mesh.primitive_cone_add(vertices=32,radius1=r,radius2=r if r2==None else r2,depth=v.length)
 o=finish(c,(a+z)/2,min(.001,r*.15));o.rotation_euler=v.to_track_quat('Z','Y').to_euler();return o
def rings(rows,c):
 n=len(rows[0]);v=sum(rows,[]);f=[]
 for j in range(len(rows)-1):
  for i in range(n):
   a=j*n+i;t=j*n+(i+1)%n;f.append((a,t,t+n,a+n))
 me=b.data.meshes.new(group);me.from_pydata(v,[],f);o=b.data.objects.new(group,me);S.collection.objects.link(o);b.context.view_layer.objects.active=o
 return finish(c,(0,0,0),0,True)
def lathe(x,y,z,profile,c):
 rings([[(x+r*cos(t),y+r*sin(t),z+h) for t in np.arange(48)*pi/24] for r,h in profile],c)
oak='D5AA78'; dark='29383D'; white='E6E5DA'; green='315B50'; gold='CE8744'
group='Interior'
for j in range(24):
 for i in range(5):
  box((-3.2+i*1.55+(j%2)*.77,-2.3+j*.2,-.024),(1.549,.199,.048),random.choice(['BC9068','C59B72']),.0007)
box((0,1.95,1.55),(6,.1,3.1),'CCD7CF')
box((2.85,0,1.55),(.1,4,3.1),'EDE6D9')
box((-2.85,0,1.55),(.1,4,3.1),'EDE6D9')
box((0,1.89,.06),(5.6,.035,.12),white)
for x in [-1.58,-.76]:
 for z in [1.2,2.05]:box((x,1.87,z),(.8,.025,.84),'DAEFF6')
for x in [-2,-1.17,-.34]:box((x,1.83,1.62),(.045,.09,1.78),white)
for z in [.75,1.625,2.5]:box((-1.17,1.83,z),(1.73,.09,.045),white)
box((-1.17,1.76,.73),(1.86,.28,.045),oak)
for j in range(7):box((-1.17,1.75,2.47-j*.05),(1.77,.075,.013),white).rotation_euler.x=.32
for x in [.48,1.18,1.88]:
 box((x,1.862,1.65),(.56,.048,.76),dark)
 box((x,1.833,1.65),(.532,.014,.732),'F7F0DC')
 for j,c in enumerate([gold,'61918D',green]):
  ball((x+.07*cos(4*x+j),1.82-j*.009,1.78-j*.139),(.12+j*.032,.006,.115),c)
box((1.16,1.57,.4),(2.02,.5,.58),'AA7951',.012)
for x in [.43,.92,1.41,1.9]:
 box((x,1.31,.395),(.484,.035,.54),oak)
 rod((x,1.29,.58),(x,1.25,.58),.014,dark)
for x in [.26,2.06]:
 for y in [1.41,1.72]:rod((x,y,0),(x,y,.13),.032,dark)
for j in range(10):
 x=.39+j*.049;h=random.uniform(.17,.31)
 box((x,1.56,.69+h/2),(.047,.19,h),random.choice([white,dark,green,gold,'A75337']))
 box((x,1.462,.74),(.038,.005,.009),'E1CE99')
def plant(x,y,z,k):
 rod((x,y,z),(x,y,z+.22*k),.1*k,'B76143',.146*k)
 rod((x,y,z+.22*k),(x,y,z+.225*k),.134*k,'46332A')
 for j in range(21):
  t=j*2.4;v=Vector((cos(t)*.27,sin(t)*.27,random.uniform(.18,.68)))*k
  a=Vector((x,y,z+.21*k));rod(a,a+v*.79,.004*k,green)
  o=ball(a+v*.84,(.066*k,.017*k,.156*k),random.choice([green,'65924A','427759']));o.rotation_euler=v.to_track_quat('Z','Y').to_euler()
plant(1.8,1.57,.69,.76);plant(-2,1.18,0,1.65)
for x,group in [(-.55,'PickTable'),(.55,'PlaceTable')]:
 box((x,0,.7375),(1.06,1,.045),oak,.008)
 for y in [-.41,.41]:
  box((x,y,.676),(.94,.046,.072),dark,.004)
  for a in [x-.44,x+.44]:
   box((a,y,.36),(.058,.058,.71),dark,.006)
   box((a,y,.012),(.062,.062,.024),'171B1F')
 for a in [x-.44,x+.44]:box((a,0,.677),(.048,.82,.07),dark)
group='Mug';x,y,z=-.51,-.105,.761
lathe(x,y,z,[(0,0),(.029,0),(.032,.004),(.035,.092),(.034,.095),(.031,.095),(.03,.009),(0,.009)],'157F86')
rings([[(x-.031-.031*sin(a)+.005*cos(t)*sin(a),y+.005*sin(t),z+.049+.032*cos(a)-.005*cos(t)*cos(a)) for t in np.arange(16)*pi/8] for a in np.linspace(0,pi,32)],'157F86')
group='Apple';x,y=-.292,-.195
rings([[(x+r*cos(t)*(1+.023*cos(t*5)),y+r*sin(t)*(1+.023*cos(t*5)),z+h) for t in np.arange(48)*pi/24] for r,h in [(0,.004),(.014,0),(.021,.002),(.03,.013),(.035,.032),(.035,.046),(.03,.058),(.023,.064),(.014,.065),(.007,.06),(0,.056)]],'BC2028')
rod((x,y,z+.056),(x+.006,y,z+.08),.0023,'57402A')
o=ball((x+.016,y,z+.074),(.016,.006,.0015),'518139');o.rotation_euler.y=-.31
group='Banana'
def bn(u):return (-.5+.101*u,-.335+.04*u*u,z+.019+.009*u*u)
rows=[]
for u in np.linspace(-1,1,45):
 a,b1,h=bn(u);r=.019*(1-.8*u**4)
 rows.append([(a-.74*u*r*cos(t),b1+r*cos(t),h+r*sin(t)) for t in np.arange(24)*pi/12])
rings(rows,'F4C12D')
rod(bn(-1),(-.61,-.285,.795),.005,'61442B')
rod(bn(1),(-.387,-.276,.803),.0065,'A7A23A',.005)
rod((-.387,-.276,.803),(-.385,-.273,.805),.006,'57402A')
group='Pen'
def pen(u):return (-.159+.26*u,-.316+.966*u,z+.007)
for i,j,r,r2,c in [(-.075,-.059,.0006,.006,'B8BFC2'),(-.059,-.025,.006,.006,dark),(-.025,.046,.006,.006,'2354AB'),(.046,.05,.0065,.0065,'B8BFC2'),(.05,.071,.006,.006,'2354AB'),(.071,.077,.004,.004,dark)]:rod(pen(i),pen(j),r,c,r2)
rod(Vector(pen(.026))+Vector((0,0,.007)),Vector(pen(.067))+Vector((0,0,.005)),.0014,'BCC7CE')
b.context.view_layer.update();dg=b.context.evaluated_depsgraph_get()
data={}
for o,g,c in items:
 ev=o.evaluated_get(dg);me=ev.data;me.calc_loop_triangles()
 v,f=data.setdefault(g,{}).setdefault(c,[[],[]]);n=len(v)
 v.extend([list(ev.matrix_world@a.co) for a in me.vertices]);f.extend([i+n for a in me.loop_triangles for i in a.vertices])
(D/'meshes.json').write_text(json.dumps(data))
for n,v,f,c in json.loads((D/'robot.json').read_text()):
 group='Panda';me=b.data.meshes.new(n);me.from_pydata(v,[],np.array(f).reshape(-1,3).tolist());o=b.data.objects.new(n,me);S.collection.objects.link(o);b.context.view_layer.objects.active=o
 finish(''.join('%02x'%int(min(1,i)*255) for i in c),(0,0,0),0,True)
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
for p,e,size in [((-1.6,1.15,2.4),135,1.5),((1,-1.5,3.1),115,2.4),((-2,-1,2),50,1.8)]:
 b.ops.object.light_add(type='AREA',location=p);o=b.context.object;o.data.energy=e;o.data.size=size;aim(o,(0,0,.7))
S.world=b.data.worlds.new('Daylight');S.world.color=(.32,.34,.36)
b.ops.object.camera_add(location=(1.28,-3.04,2.14));S.camera=b.context.object;aim(S.camera,(-.04,0,.88));S.camera.data.lens=46
b.context.preferences.filepaths.save_version=0;S.render.engine='CYCLES';S.cycles.samples=10;S.cycles.use_denoising=True
S.render.resolution_x=1280;S.render.resolution_y=880;S.render.resolution_percentage=100
S.render.filepath=str(D/'room.png')
b.ops.wm.save_as_mainfile(filepath=str(D/'Indoor.blend'))
b.ops.render.render(write_still=True)
S.camera.location=(-.97,-1.04,1.66);aim(S.camera,(-.355,-.219,.79));S.camera.data.lens=73;S.render.filepath=str(D/'detail.png');b.ops.render.render(write_still=True)
