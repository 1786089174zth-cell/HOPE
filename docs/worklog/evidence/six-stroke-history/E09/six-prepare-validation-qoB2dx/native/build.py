from pathlib import Path
import subprocess as sp, shlex
out=Path('/home/tianhe/ppq004-view/six-prepare-validation-qoB2dx/native')
out.mkdir(exist_ok=True)
base=Path('/home/tianhe/ppq004-view/gate3-100-work/native/a3_deploy/a3_deploy_example')
src=Path('/home/tianhe/ppq004-view/hope-dual-stream/a3_deploy/a3_deploy_example')
build=base/'build/a3_pkg_x86_64/src/a3/a3_deploy_onnx_ref'
target=build/'CMakeFiles/a3_deploy_onnx_ref_pingpong.dir'
flags={}
for line in (target/'flags.make').read_text().splitlines():
 if ' = ' in line:
  k,v=line.split(' = ',1); flags[k]=shlex.split(v.replace(str(base/'src'),str(src/'src')))
cmd=['c++',*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],'-O1','-DNDEBUG','-std=c++20']
link=shlex.split((target/'link.txt').read_text())
for i,arg in enumerate(link):
 if arg.endswith('.cpp.o'):
  rel=arg.split('.dir/',1)[1][:-2]
  obj=out/arg.split('/')[-1]
  print('compile',rel,flush=True)
  if rel.endswith("a3_pingpong_main.cpp") or not obj.exists(): sp.run([*cmd,'-c',src/'src/a3/a3_deploy_onnx_ref'/rel,'-o',obj],check=True)
  link[i]=str(obj)
link[link.index('-o')+1]=str(out/'a3_deploy_onnx_ref_pingpong')
obj=out/'pp_humanlike_policy.o'
sp.run([*cmd,'-c',src/'src/a3/a3_deploy_onnx_ref/src/a3_deploy/pp_humanlike_policy.cpp','-o',obj],check=True)
link.insert(1,str(obj))
sp.run(link,cwd=build,check=True)
