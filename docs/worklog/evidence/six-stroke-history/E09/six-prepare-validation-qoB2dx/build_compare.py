from pathlib import Path
import shlex, subprocess, sys
p=Path(sys.argv[1])
base=Path('/home/tianhe/ppq004-view/gate3-100-work/native/a3_deploy/a3_deploy_example')
src=Path('/home/tianhe/ppq004-view/hope-dual-stream/a3_deploy/a3_deploy_example')
build=base/'build/a3_pkg_x86_64/src/a3/a3_deploy_onnx_ref'
target=build/'CMakeFiles/a3_deploy_onnx_ref_pingpong.dir'
flags={}
for line in (target/'flags.make').read_text().splitlines():
    if ' = ' in line:
        k,v=line.split(' = ',1)
        flags[k]=shlex.split(v.replace(str(base/'src'),str(src/'src')))
subprocess.run(['c++',*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],'-O1','-DNDEBUG','-std=c++20','-c',str(p/'compare.cpp'),'-o',str(p/'compare.o')],check=True)
args=[s for s in shlex.split((target/'link.txt').read_text()) if not s.endswith('.cpp.o')]
args[args.index('-o')+1]=str(p/'compare')
args.insert(1,str(p/'compare.o'))
subprocess.run(args,cwd=build,check=True)
