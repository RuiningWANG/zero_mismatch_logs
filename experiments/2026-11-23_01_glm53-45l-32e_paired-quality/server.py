if __name__=='__main__':
 import sys,json,os,sglang,torch_npu
 import sglang.srt.layers.attention.linear.kda_backend as kda
 level=torch_npu.npu._get_deterministic_level()
 site=getattr(sys.modules.get('sitecustomize'),'__file__',None)
 print('PAIRED_SOURCE '+json.dumps({'sglang':sglang.__file__,'site':site,'kda':kda.__file__,'level':level}),flush=True)
 assert (level==3)==(os.environ['PAIR_ARM']=='aligned')
 from sglang.launch_server import run_server,prepare_server_args,load_plugins
 load_plugins()
 run_server(prepare_server_args(sys.argv[1:]))
