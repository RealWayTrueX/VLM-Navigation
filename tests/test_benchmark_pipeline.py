"""Synthetic subprocess supervision tests; never model or benchmark execution."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('benchmark_pipeline', ROOT / 'scripts/run_benchmark_pipeline.py')
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)
SUPPORT = PIPELINE.SUPPORT

# This child fabricates records in a TemporaryDirectory solely to test orchestration.
# It neither imports ML/simulation libraries nor accesses any actual scene files.
FAKE_LAUNCHER = r'''
import argparse, importlib.util, json, os
from pathlib import Path
import sys, time
p=argparse.ArgumentParser()
p.add_argument('--stage'); p.add_argument('--run-id'); p.add_argument('--gpus')
p.add_argument('--sim-gpu-ids'); p.add_argument('--seed'); p.add_argument('--foreground',action='store_true')
p.add_argument('--save-video',action='store_true'); p.add_argument('--resume',action='store_true')
a=p.parse_args()
root=Path(os.environ['VLN_RUNTIME_ROOT'])
control=json.loads((root/'control.json').read_text())
spec=importlib.util.spec_from_file_location('support',control['support'])
support=importlib.util.module_from_spec(spec); spec.loader.exec_module(support)
run=root/'outputs'/a.run_id; run.mkdir(parents=True,exist_ok=True)
with (root/'launches.jsonl').open('a') as f:
 f.write(json.dumps({'stage':a.stage,'resume':a.resume,'gpus':a.gpus,'video':a.save_video})+'\n')
manifest_path=root/'configs/manifests'/({'one':'1.json'}.get(a.stage,a.stage+'.json'))
manifest,keys=support.load_manifest(manifest_path)
if not (run/'run_metadata.json').exists():
 support.atomic_json(run/'run_metadata.json',{'run_id':a.run_id,'config_fingerprint':'synthetic-test',
   'identity':{'manifest_sha256':support.sha256_file(manifest_path)}})
 support.atomic_json(run/'manifest.json',manifest)
if control.get('sleep_stage')==a.stage:
 (root/'child_started').write_text(str(os.getpid()))
 time.sleep(60)
mode=control.get('mode','success')
limit=1 if mode=='partial_failure' and a.stage=='20' and not a.resume else len(keys)
done=support.completed_keys(run,'synthetic-test',keys)
for index in range(limit):
 if keys[index] in done: continue
 row=dict(manifest['episodes'][index],episode_key=keys[index],run_id=a.run_id,
  dataset=manifest['dataset'],split=manifest['split'],config_fingerprint='synthetic-test',
  status='completed',termination_reason='stop',steps=1,actions=[0],
  trajectory=[{'position':[0,0,0]},{'position':[0,0,0]}],
  seed=1,rank=index%2,elapsed_seconds=10.0,peak_gpu_allocated_bytes=1000+index,
  episode_instruction='Fabricated infrastructure record',
  metrics={'success':0,'spl':0,'oracle_success':0,'distance_to_goal':5.0})
 support.append_jsonl(run/f'rank_{index%2}.jsonl',row)
count=len(support.completed_keys(run,'synthetic-test',keys))
summary={'config_fingerprint':'synthetic-test','expected':len(keys),'completed':count,
 'ready_for_full_claim':count==len(keys),'record_problems':[],'conflicting_completed':[],
 'metrics':{'sr':0.0,'spl':0.0}}
support.atomic_json(run/'summary.json',summary)
code=4 if count<len(keys) else 0
if mode=='zero_exit_incomplete' and a.stage=='20':
 # A misleading process exit must not override incomplete raw-record coverage.
 rows=run/'rank_0.jsonl'; rows.write_text('')
 code=0
if mode=='missing_scene':
 support.atomic_json(run/'preflight.json',{'status':'blocked','problems':['synthetic missing scene']})
 code=2
(run/'exitcode').write_text(str(code)+'\n')
(run/'launcher_exitcode').write_text(str(code)+'\n')
sys.exit(code)
'''


class BenchmarkPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='pipeline_unit_')
        self.root = Path(self.temporary.name)
        (self.root / 'configs/manifests').mkdir(parents=True)
        self.fake = self.root / 'fake_launcher.py'
        self.fake.write_text(FAKE_LAUNCHER)
        self.control = {'support': str(ROOT / 'integrations/streamvln/scripts/eval_support.py')}
        self.write_control()
        for stage in PIPELINE.STAGES:
            rows = [{'scene_id': 'mp3d/synthetic-only/synthetic-only.glb', 'episode_id': str(i)}
                    for i in range(PIPELINE.COUNTS[stage])]
            SUPPORT.atomic_json(self.root / 'configs/manifests' / PIPELINE.MANIFEST_NAMES[stage],
                {'dataset': SUPPORT.DATASET, 'split': 'val_unseen', 'synthetic_infrastructure_test': True,
                 'episodes': rows})
        self.plan = {'schema_version':1,'pipeline_id':'synthetic','runtime_root':str(self.root),
            'stages':['one','20'],'completed_stages':{},'run_ids':{'one':'synthetic_one','20':'synthetic_20'},
            'manifest_sha256':{stage:SUPPORT.sha256_file(PIPELINE.fixed_manifest(self.root,stage)[0])
                               for stage in PIPELINE.STAGES},
            'single_gpu':'1','dual_gpus':'0,1','single_sim_gpu':'0','dual_sim_gpus':'0,1',
            'video_stages':['one','20'],'seed':20260915,'poll_seconds':0.02,'token':'test-owned-token',
            'launcher_prefix':[sys.executable,str(self.fake)]}
        self.directory = self.root / 'outputs/pipelines/synthetic'

    def write_control(self):
        SUPPORT.atomic_json(self.root/'control.json',self.control)

    def tearDown(self):
        if (self.directory/'plan.json').exists():
            state=PIPELINE.read_json(self.directory/'state.json',{})
            identity=PIPELINE.read_json(self.directory/'supervisor.json')
            if state.get('status') in ('starting','running') and PIPELINE.same_process(identity):
                os.kill(identity['pid'],signal.SIGTERM)
                deadline=time.monotonic()+5
                while PIPELINE.same_process(identity) and time.monotonic()<deadline:
                    time.sleep(0.02)
            for detail in state.get('stages',{}).values():
                PIPELINE._signal_owned_group(detail.get('child'),self.plan['token'],signal.SIGKILL)
        self.temporary.cleanup()

    def launches(self):
        return [json.loads(line) for line in (self.root/'launches.jsonl').read_text().splitlines()]

    def wait_for(self, predicate, seconds=10):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if predicate(): return
            time.sleep(0.02)
        self.fail('Timed out waiting for the synthetic subprocess')

    def test_zero_navigation_success_passes_all_technical_stages(self):
        code=PIPELINE.launch_pipeline(self.plan,self.directory,foreground=True)
        self.assertEqual(code,0)
        state=PIPELINE.read_json(self.directory/'state.json')
        self.assertEqual(state['status'],'completed')
        self.assertEqual([row['stage'] for row in self.launches()],['one','20'])
        self.assertTrue(all(row['video'] for row in self.launches()))
        self.assertTrue(all(row['gpus']=='1' for row in self.launches()))
        self.assertTrue(PIPELINE.inspect_run(self.root,'20','synthetic_20')['passed'])
        self.assertEqual(state['stages']['20']['metrics']['sr'],0.0)
        self.assertTrue(list(self.directory.glob('attempts/20/*/runtime_snapshot/summary.json')))

    def test_failure_stops_and_resume_skips_completed_stage(self):
        self.control['mode']='partial_failure'; self.write_control()
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,foreground=True),4)
        self.assertEqual(PIPELINE.read_json(self.directory/'state.json')['status'],'failed')
        changed=copy.deepcopy(self.plan); changed['seed']+=1
        with self.assertRaisesRegex(ValueError,'unchanged saved plan'):
            PIPELINE.launch_pipeline(changed,self.directory,resume=True,foreground=True)
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,resume=True,foreground=True),0)
        self.assertEqual([(row['stage'],row['resume']) for row in self.launches()],
                         [('one',False),('20',False),('20',True)])
        self.assertEqual(PIPELINE.inspect_run(self.root,'20','synthetic_20')['progress']['completed'],20)

    def test_zero_exit_and_stale_complete_summary_do_not_override_raw_records(self):
        self.control['mode']='zero_exit_incomplete'; self.write_control()
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,foreground=True),3)
        audit=PIPELINE.inspect_run(self.root,'20','synthetic_20')
        self.assertFalse(audit['passed'])
        self.assertLess(audit['progress']['completed'],20)

    def test_missing_scene_preflight_exit_stops_before_next_stage(self):
        self.control['mode']='missing_scene'; self.write_control()
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,foreground=True),2)
        self.assertEqual([row['stage'] for row in self.launches()],['one'])
        self.assertTrue(list(self.directory.glob('attempts/one/*/runtime_snapshot/preflight.json')))

    def test_200_full_requires_completed_one_and_20_and_uses_dual_gpu(self):
        plan=copy.deepcopy(self.plan)
        plan.update(stages=['200','full'],run_ids={'200':'synthetic_200','full':'synthetic_full'})
        with self.assertRaisesRegex(ValueError,'completed-stage one'):
            PIPELINE.launch_pipeline(plan,self.directory,foreground=True)
        self.assertFalse(self.directory.exists())
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,foreground=True),0)
        plan['completed_stages']={'one':'synthetic_one','20':'synthetic_20'}
        PIPELINE.validate_plan(plan)
        command=PIPELINE.stage_command(plan,'200',False)
        self.assertEqual(command[command.index('--gpus')+1],'0,1')
        self.assertNotIn('--save-video',command)
        manifest=self.root/'configs/manifests/200.json'
        data=PIPELINE.read_json(manifest); data['episodes'].pop(); SUPPORT.atomic_json(manifest,data)
        with self.assertRaises(ValueError): PIPELINE.validate_plan(plan)

    def test_pilot_projection_uses_observed_rank_timings(self):
        command=self.plan['launcher_prefix']+['--stage','200','--run-id','timing_pilot',
            '--gpus','0,1','--sim-gpu-ids','0,1','--seed','1','--foreground']
        subprocess.run(command,env=dict(os.environ,VLN_RUNTIME_ROOT=str(self.root)),check=True)
        projection=PIPELINE.estimate_full(self.root,'timing_pilot',wall_seconds=1100.0)
        self.assertEqual(projection['status'],'estimated')
        self.assertEqual(projection['estimated_full_wall_seconds'],9300.0)
        self.assertEqual(projection['per_rank']['0']['full_assigned'],920)
        self.assertEqual(projection['per_rank']['1']['full_assigned'],919)
        self.assertGreater(projection['estimated_full_raw_log_bytes'],projection['pilot_raw_log_bytes'])
        metadata_path=self.root/'outputs/timing_pilot/run_metadata.json'
        metadata=PIPELINE.read_json(metadata_path)
        metadata['identity']['parameters']={'world_size':None}
        SUPPORT.atomic_json(metadata_path,metadata)
        self.assertEqual(PIPELINE.estimate_full(self.root,'timing_pilot')['status'],'unavailable')

    def test_background_stop_resume_and_status_are_read_only(self):
        self.plan['stages']=['one']; self.plan['run_ids']={'one':'synthetic_one'}
        self.control['sleep_stage']='one'; self.write_control()
        result=PIPELINE.launch_pipeline(self.plan,self.directory)
        self.assertEqual(result['status'],'started')
        # state.json is replaced atomically by the background supervisor; network disks can hide it briefly.
        self.wait_for(lambda:(PIPELINE.read_json(self.directory/'state.json') or {}).get('supervisor')==result['supervisor'])
        self.wait_for(lambda:(self.root/'child_started').exists())
        with self.assertRaisesRegex(ValueError,'active supervisor'):
            PIPELINE.launch_pipeline(self.plan,self.directory,resume=True)
        files=[path for path in self.directory.rglob('*') if path.is_file() and path.name not in ('state.json','progress.jsonl')]
        snapshots={str(path):path.read_bytes() for path in files}
        status=PIPELINE.status_pipeline(self.directory,refresh=True)
        self.assertTrue(status['supervisor_alive'])
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('habitat',sys.modules)
        for path,payload in snapshots.items(): self.assertEqual(Path(path).read_bytes(),payload)
        self.assertEqual(PIPELINE.stop_pipeline(self.directory)['status'],'stop_requested')
        self.wait_for(lambda:PIPELINE.read_json(self.directory/'state.json',{}).get('status')=='interrupted')
        # The supervisor writes state.json before exitcode; on slow shared disks the gap is visible.
        self.wait_for(lambda:PIPELINE.exit_code(self.directory/'exitcode') is not None)
        self.assertEqual(PIPELINE.exit_code(self.directory/'exitcode'),143)
        self.control.pop('sleep_stage'); self.write_control()
        self.wait_for(lambda:not PIPELINE.same_process(PIPELINE.read_json(self.directory/'supervisor.json')))
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,resume=True,foreground=True),0)
        self.assertTrue(self.launches()[-1]['resume'])

    def test_killed_supervisor_cannot_duplicate_its_surviving_stage(self):
        self.plan['stages']=['one']; self.plan['run_ids']={'one':'synthetic_one'}
        self.control['sleep_stage']='one'; self.write_control()
        launched=PIPELINE.launch_pipeline(self.plan,self.directory)
        self.wait_for(lambda:(self.root/'child_started').exists())
        identity=launched['supervisor']
        self.assertEqual(identity['pgid'],identity['pid'])
        os.kill(identity['pid'],signal.SIGKILL)
        self.wait_for(lambda:not PIPELINE.same_process(identity))
        with self.assertRaisesRegex(ValueError,'previous stage process is still alive'):
            PIPELINE.launch_pipeline(self.plan,self.directory,resume=True,foreground=True)
        result=PIPELINE.stop_pipeline(self.directory)
        self.assertEqual(result['status'],'orphan_stop_requested')
        state=PIPELINE.read_json(self.directory/'state.json')
        child=state['stages']['one']['child']
        self.wait_for(lambda:not PIPELINE.owned_group_members(child,self.plan['token']))
        self.control.pop('sleep_stage'); self.write_control()
        self.assertEqual(PIPELINE.launch_pipeline(self.plan,self.directory,resume=True,foreground=True),0)


class LegacyBackgroundLaunchTests(unittest.TestCase):
    """Run the real Bash supervisor with synthetic Python commands, never a GPU."""
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='legacy_launch_unit_')
        self.root=Path(self.temporary.name)
        self.scripts=self.root/'scripts'; self.scripts.mkdir()
        self.binary=self.root/'bin'; self.binary.mkdir()
        (self.root/'src/StreamVLN').mkdir(parents=True)
        self.wrapper=self.scripts/'run_eval.sh'
        shutil.copy2(ROOT/'integrations/streamvln/scripts/run_eval.sh',self.wrapper)
        (self.scripts/'activate_project.sh').write_text('''
if [[ -n ${VLN_LAUNCH_READY_FILE:-} ]]; then
  [[ ${VLN_TEST_STARTUP_FAILURE:-0} == 0 ]] || exit 17
  sleep 0.4
fi
export VLN_PROJECT_ROOT="$VLN_TEST_RUNTIME"
export VLN_LEGACY_CODE_ROOT="$VLN_TEST_RUNTIME"
export VLN_MODEL_DIR="$VLN_TEST_RUNTIME/weights"
export PATH="$VLN_TEST_RUNTIME/bin:$PATH"
export PYTHONPATH=""
''')
        fake_python=self.binary/'python'
        fake_python.write_text('#!'+sys.executable+'\n'+'''import json, os, sys, time
from pathlib import Path
root=Path(os.environ['VLN_TEST_RUNTIME'])
if sys.argv[1]=='-m':
 (root/'fake_torch_started').write_text('synthetic supervision test only')
 time.sleep(0.8)
 (root/'fake_torch_finished').write_text('done')
elif len(sys.argv)>2 and sys.argv[2]=='preflight':
 Path(sys.argv[sys.argv.index('--report')+1]).write_text('{"synthetic":true}')
elif len(sys.argv)>2 and sys.argv[2]=='prepare-run':
 run=Path(sys.argv[sys.argv.index('--run-dir')+1])
 (run/'run_metadata.json').write_text('{"synthetic":true}')
 (root/'prepare_args.json').write_text(json.dumps(sys.argv[3:]))
elif sys.argv[1].endswith('streamvln_eval.py'):
 names=('__EGL_VENDOR_LIBRARY_FILENAMES','MESA_EXTENSION_OVERRIDE','LP_NUM_THREADS','VLN_SIM_GPU_IDS','CUDA_VISIBLE_DEVICES')
 (root/('eval_env_%s.json'%os.environ['VLN_RANK'])).write_text(json.dumps({n:os.environ.get(n) for n in names}))
''')
        fake_python.chmod(0o755)
        self.environment=dict(os.environ,VLN_TEST_RUNTIME=str(self.root))
        for name in ('CUDA_VISIBLE_DEVICES','__EGL_VENDOR_LIBRARY_FILENAMES','MESA_EXTENSION_OVERRIDE','LP_NUM_THREADS'):
            self.environment.pop(name,None)
        self.run=self.root/'outputs/background_fixture'

    def tearDown(self):
        if (self.run/'launcher.pid').exists():
            identity=PIPELINE.process_identity(int((self.run/'launcher.pid').read_text()))
            if identity and identity['pgid']==identity['pid']:
                os.killpg(identity['pgid'],signal.SIGKILL)
        self.temporary.cleanup()

    def launch(self,**kwargs):
        return subprocess.run(['bash',str(self.wrapper),'--run-id','background_fixture'],
            env=self.environment,capture_output=True,text=True,timeout=10,**kwargs)

    def run_foreground(self,*arguments):
        return subprocess.run(['bash',str(self.wrapper),'--run-id','background_fixture','--foreground',
            '--launcher','procs','--gpus','0',*arguments],
            env=self.environment,capture_output=True,text=True,timeout=20)

    def rank_environment(self,rank):
        return json.loads((self.root/f'eval_env_{rank}.json').read_text())

    def test_renderer_selects_egl_driver_and_enters_the_fingerprint(self):
        result=self.run_foreground()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.rank_environment(0),{'__EGL_VENDOR_LIBRARY_FILENAMES':None,
            'MESA_EXTENSION_OVERRIDE':None,'LP_NUM_THREADS':None,'VLN_SIM_GPU_IDS':'0','CUDA_VISIBLE_DEVICES':'0'})
        prepare=json.loads((self.root/'prepare_args.json').read_text())
        self.assertEqual(prepare[prepare.index('--renderer')+1],'gpu')
        vendor=self.root/'50_mesa.json'
        self.environment['VLN_MESA_EGL_VENDOR_JSON']=str(vendor)
        missing=self.run_foreground('--renderer','llvmpipe')
        self.assertEqual(missing.returncode,2)
        self.assertIn('Mesa',missing.stderr)
        vendor.write_text('{}')
        conflicting=self.run_foreground('--renderer','llvmpipe','--sim-gpu-ids','0')
        self.assertEqual(conflicting.returncode,2)
        result=self.run_foreground('--renderer','llvmpipe','--procs-per-gpu','2')
        self.assertEqual(result.returncode,0,result.stderr)
        cpus=int(subprocess.run(['nproc'],env=self.environment,capture_output=True,text=True).stdout)
        for rank in (0,1):
            environment=self.rank_environment(rank)
            self.assertEqual(environment['__EGL_VENDOR_LIBRARY_FILENAMES'],str(vendor))
            self.assertEqual(environment['MESA_EXTENSION_OVERRIDE'],'-GL_KHR_texture_compression_astc_ldr')
            self.assertEqual(environment['VLN_SIM_GPU_IDS'],'-1')
            self.assertEqual(int(environment['LP_NUM_THREADS']),max(1,cpus//2))
        prepare=json.loads((self.root/'prepare_args.json').read_text())
        self.assertEqual(prepare[prepare.index('--renderer')+1],'llvmpipe')
        self.assertEqual(prepare[prepare.index('--sim-gpu-ids')+1],'-1')

    def test_procs_ranks_render_on_the_only_gpu_they_see(self):
        # Two GPUs, three ranks each: every rank sees one card, which EGL numbers 0 (device 1 failed at startup).
        result=self.run_foreground('--gpus','0,1','--procs-per-gpu','3')
        self.assertEqual(result.returncode,0,result.stderr)
        for rank in range(6):
            environment=self.rank_environment(rank)
            self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],str(rank%2))
            self.assertEqual(environment['VLN_SIM_GPU_IDS'],'0')
        prepare=json.loads((self.root/'prepare_args.json').read_text())
        self.assertEqual(prepare[prepare.index('--sim-gpu-ids')+1],'0,0')
        wrong=self.run_foreground('--gpus','0,1','--sim-gpu-ids','0,1')
        self.assertEqual(wrong.returncode,2)
        self.assertIn('--sim-gpu-ids must be 0',wrong.stderr)
        explicit=self.run_foreground('--gpus','0,1','--sim-gpu-ids','0,0','--procs-per-gpu','3','--resume')
        self.assertEqual(explicit.returncode,0,explicit.stderr)
        prepare=json.loads((self.root/'prepare_args.json').read_text())
        self.assertEqual(prepare[prepare.index('--sim-gpu-ids')+1],'0,0')

    def test_default_launch_waits_for_detached_worker_and_retains_lock(self):
        started=time.monotonic()
        result=self.launch()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertGreaterEqual(time.monotonic()-started,0.35)
        ready=PIPELINE.read_json(self.run/'launcher_ready.json')
        self.assertEqual(ready['pid'],ready['pgid'])
        self.assertEqual(ready['pid'],ready['sid'])
        self.assertTrue(PIPELINE.process_identity(ready['pid']))
        duplicate=self.launch()
        self.assertEqual(duplicate.returncode,2)
        self.assertIn('already active',duplicate.stderr)
        deadline=time.monotonic()+5
        while PIPELINE.exit_code(self.run/'exitcode') is None and time.monotonic()<deadline:
            time.sleep(0.03)
        self.assertEqual(PIPELINE.exit_code(self.run/'exitcode'),0)
        self.assertEqual(PIPELINE.exit_code(self.run/'launcher_exitcode'),0)
        self.assertTrue((self.root/'fake_torch_finished').exists())

    def test_startup_failure_is_nonzero_and_never_claims_persistence(self):
        self.environment['VLN_TEST_STARTUP_FAILURE']='1'
        result=self.launch()
        self.assertEqual(result.returncode,17,result.stderr)
        self.assertEqual(PIPELINE.exit_code(self.run/'launcher_exitcode'),17)
        self.assertFalse((self.run/'launcher_ready.json').exists())
        self.assertNotIn('Detached supervisor ready',result.stdout)
        self.assertFalse((self.root/'fake_torch_started').exists())


if __name__=='__main__':
    unittest.main()
