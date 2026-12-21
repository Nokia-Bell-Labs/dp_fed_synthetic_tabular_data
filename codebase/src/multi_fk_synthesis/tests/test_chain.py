from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from multi_fk_synthesis.contract import prepare, validate_prepared, TABLES
from multi_fk_synthesis.runtime import load, preflight, run, compose
from main.implementation.data import load_schema, load_manifest
from main.implementation.measurement import ClientMeasurements
from main.implementation.runtime import Coordinator

@pytest.fixture
def experiment(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    domains = {'users': {}, 'orders': {'weekday': 2}, 'order_products': {'category': 2}}
    for name, attrs in domains.items():
        (source / f'{name}_domain.json').write_text(json.dumps({a: {'size': d} for a,d in attrs.items()}))
    pd.DataFrame({'user_id': np.arange(60)}).to_csv(source/'users.csv',index=False)
    pd.DataFrame({'order_id':np.arange(120),'weekday':np.arange(120)%2,'user_id':np.arange(120)//2}).to_csv(source/'orders.csv',index=False)
    pd.DataFrame({'od_id':np.arange(240),'category':np.arange(240)%2,'order_id':np.arange(240)//2}).to_csv(source/'order_products.csv',index=False)
    history = tmp_path / 'order_history.csv'
    orders = pd.read_csv(source / 'orders.csv')
    orders['order_number'] = orders.groupby('user_id').cumcount() + 1
    orders.to_csv(history, index=False)
    prepared = prepare(source, tmp_path / 'prepared', clients=2, orders_cap=2, items_cap=2,
                       order_history=history)
    base = json.loads((Path(__file__).parents[2]/'configs/instacart-1fk-federated-local.json').read_text())
    base['privacy']['epsilon_target']=100.
    base['mechanism']['permutation_order']=2
    base['selection'].update(max_marginal_attributes=3,max_candidate_domain_cells=100,
        structure_learning_iterations=1,marginal_queries_per_iteration=1,screening_candidates_per_iteration=4,
        existing_structure_learning_iterations=1,existing_marginal_queries_per_iteration=1,
        clique_attribute_count=4,lambda_usefulness=.001)
    base['mrf'].update(max_iterations=5,max_factor_cells=1000,max_total_clique_cells=10000)
    base['execution'].update(device='cpu',gpu_ids=[],client_processes=1,mrf_processes=1,npm_chunk_tuples=32)
    basepath=tmp_path/'base.json'; basepath.write_text(json.dumps(base))
    config=tmp_path/'multi.json'
    config.write_text(json.dumps({'base_config':str(basepath),'method':'federated-local',
        'data_dir':str(prepared),'output_dir':str(tmp_path/'result'),'orders_budget_fraction':.5}))
    return config,basepath,prepared

@pytest.mark.parametrize('method,transport,label',[
    ('federated','local_dp','federated-local'),
    ('federated_central_dp','central_dp','federated-trusted-coordinator')])
def test_real_cpu_three_table_run(experiment,method,transport,label):
    path,basepath,directory=experiment
    base=json.loads(basepath.read_text()); base['method']=method; base['privacy']['transport']=transport
    basepath.write_text(json.dumps(base))
    settings=json.loads(path.read_text()); settings['method']=label; path.write_text(json.dumps(settings))
    report=run(path); output=Path(settings['output_dir'])
    assert report['status']=='completed'
    users,orders,items=[pd.read_csv(output/f'synthetic_{n}.csv') for n in TABLES]
    assert len(users) and len(orders) and len(items)
    assert orders.user_id.isin(users.user_id).all() and items.order_id.isin(orders.order_id).all()
    assert orders.groupby('user_id').size().le(2).all() and items.groupby('order_id').size().le(2).all()
    ledger=json.loads((output/'privacy_ledger.json').read_text())
    assert report['privacy']['transport'] == transport
    assert ledger['composed']['transport'] == transport
    if transport == 'central_dp':
        for stage in ledger['stages']:
            assert stage['trusted_coordinator']['transport'] == transport
    assert ledger['composed']['epsilon']<=100+1e-7
    stage=json.loads((output/'edge-1/run_report.json').read_text())
    assert stage['root_sensitivity']==2
    for source in stage['measurement']['sources']:
        d=source['descriptor']
        if d['release_type']!='projected': assert d['sensitivity']==2
        sigma2=(d['sensitivity']/d['mu'])**2
        assert source['aggregate_variance']==pytest.approx(sigma2*(1 if method=='federated_central_dp' else 2))
    with pytest.raises(FileExistsError): run(path)

def test_bound_is_enforced_in_worker_and_projection(experiment):
    path,_,_=experiment
    _,schema,configs,_,total=load(path); plans=preflight(configs,schema,inspect_devices=False)
    cfg,plan=configs[1],plans[1]; pair,files=load_schema(cfg.schema_path),load_manifest(cfg.manifest_path)
    stages={k:(v['family'],v['cap'],v['mu']) for k,v in plan['stages'].items()}
    worker=ClientMeasurements(files[0].client_id,(files[0],),pair,cfg.values['mechanism'],32,
        plan['mu_cap'],stages,family_limits=plan['family_caps'],root_sensitivity=2)
    coordinator=Coordinator(cfg,plan,None,None)
    full=coordinator.descriptor((),'group_size',release_type='group_size')
    with pytest.raises(PermissionError): worker.release(replace(full,sensitivity=1))
    worker.release(full)
    template=next(iter(plan['dependency_templates'].values()))
    projected=coordinator.descriptor(template['scope'],'dependency',release_type='projected',bins=template['bins'],dependency=True)
    with pytest.raises(PermissionError): worker.release(replace(projected,sensitivity=projected.sensitivity/2))
    worker.release(projected)
    assert sum(p['mu_cap']**2 for p in plans)==pytest.approx(total**2)

def test_split_closure_rejected(experiment):
    _,_,directory=experiment
    a,b=json.loads((directory/'clients.json').read_text())['clients']
    file=directory/a['tables']['orders']; orders=pd.read_csv(file)
    orders.loc[0,'user_id']=pd.read_csv(directory/b['tables']['users']).user_id.iloc[0]
    orders.to_csv(file,index=False)
    with pytest.raises(ValueError,match='orphan'): validate_prepared(directory)

def test_composition_is_per_owner_before_maximum():
    stages=[{'a':{'mu':1},'b':{'mu':2}},{'a':{'mu':2},'b':{'mu':1}}]
    assert compose(stages,3,1e-6)['mu']==pytest.approx(np.sqrt(5))
    with pytest.raises(PermissionError): compose(stages,2,1e-6)

def test_original_driver_preserves_orders_and_allocations(tmp_path,monkeypatch):
    import sys
    from multi_fk_synthesis.original import DRIVER
    users=pd.DataFrame({'user_id':[10,20]})
    orders=pd.DataFrame({'order_id':[4,9],'weekday':[0,1],'user_id':[10,20]})
    items=pd.DataFrame({'od_id':[2,3],'category':[0,1],'order_id':[4,9]})
    events=[]
    class Edge:
        def get_group_data(self,keys,cap): pass
        def prepare_data(self,sample,cap,order): pass
    class Data:
        def load_data(self,path): self.u_df,self.o_df,self.od_df=users,orders,items
        def get_o_u_data(self): return Edge(),users.iloc[:0]
        def get_od_o_data(self): return Edge(),orders.iloc[:0]
    class Model:
        def run(self,edge,config,parents=None,process_num=1):
            self.config=config; events.append((config,parents))
            if parents is None:
                out=orders.to_numpy().copy(); out[:,1]=1
                return users.to_numpy(),out
            np.testing.assert_array_equal(parents,[[4,1],[9,1]])
            return parents,items.to_numpy()
    monkeypatch.setitem(sys.modules,'MRF',SimpleNamespace(tools=SimpleNamespace(get_privacy_budget=lambda epsilon,delta:10)))
    monkeypatch.setitem(sys.modules,'PrivPetal',SimpleNamespace(PrivPetal=Model))
    monkeypatch.setitem(sys.modules,'PrivPetal_instacart',SimpleNamespace(InstacartData=Data))
    monkeypatch.chdir(tmp_path)
    (tmp_path/'invocation.json').write_text(json.dumps({'caps':[2,2],'permutation_order':2,
        'budget_fractions':[.3,.7],'epsilon':7,'delta':1e-6,'process_num':1,'settings':[{'sensitivity':1},{'sensitivity':2}]}))
    exec(compile(DRIVER,'driver.py','exec'),{'__name__':'__main__'})
    assert [e[0]['budget'] for e in events]==[3,7]
    assert pd.read_csv('synthetic_orders.csv').weekday.eq(1).all()


def test_upstream_initialization_with_id_only_users(experiment):
    path, basepath, _ = experiment
    base = json.loads(basepath.read_text())
    base['privacy'].update(initialization_mode='upstream', family_budget_weights={
        'group_size':.05,'dependency':.05,'initialization':.7,'refinement_screen':.02,'refinement_full':.18})
    basepath.write_text(json.dumps(base))
    assert run(path)['status'] == 'completed'


def test_modified_pair_view_rejected(experiment):
    _, _, directory = experiment
    path = directory/'edge-1/schema.json'
    schema = json.loads(path.read_text())
    schema['parent']['attributes']['weekday']['domain_size'] = 3
    path.write_text(json.dumps(schema))
    with pytest.raises(ValueError, match='edge view'):
        validate_prepared(directory)


def test_cap_violation_rejected_before_measurement(experiment):
    _, _, directory = experiment
    path = directory/'schema.json'
    schema = json.loads(path.read_text()); schema['caps'][0] = 1
    path.write_text(json.dumps(schema))
    with pytest.raises(ValueError, match='cap exceeded'):
        validate_prepared(directory)


def test_empty_clients_are_valid(experiment):
    _, _, directory = experiment
    manifest = json.loads((directory/'clients.json').read_text())['clients']
    a,b = manifest
    for name in TABLES:
        fa,fb = directory/a['tables'][name], directory/b['tables'][name]
        first,second = pd.read_csv(fa),pd.read_csv(fb)
        pd.concat([first,second]).to_csv(fa,index=False)
        second.iloc[:0].to_csv(fb,index=False)
    assert validate_prepared(directory)['privacy_root'] == 'users'


def test_reconstruction_keeps_nonconsecutive_parent_keys(experiment):
    path, _, _ = experiment
    _, schema, configs, _, _ = load(path)
    config = configs[1]
    coordinator = Coordinator(config, {'domains':{}, 'group_bins':[], 'stages':{}, 'family_caps':{}}, None, None)
    size = ('group_size',0,'',0)
    parents = {size:np.array([0,2]), ('parent',0,'weekday',0):np.array([1,0])}
    children = {(0,'category',0):np.array([-1,1]), (1,'category',0):np.array([-1,0])}
    existing = pd.DataFrame({'order_id':[17,92], 'weekday':[1,0], 'user_id':[8,8]})
    relations, report = coordinator.reconstruct(parents,children,existing)
    assert list(relations.parent.order_id)==[17,92]
    assert list(relations.child.order_id)==[92,92]


def test_native_settings_use_root_sensitivity(experiment):
    from multi_fk_synthesis.original import stage_settings
    path, _, _ = experiment
    _, _, configs, _, _ = load(path)
    for config in configs:
        config.values['upstream']={'theta':1.,'r_score_budget':.05,'group_size_budget':.05,
                                   'initialization_budget':.7,'refinement_budget':.2}
    settings = stage_settings(configs,[2,2])
    assert [s['sensitivity'] for s in settings]==[1,2]
    assert [s['group_size_sensitivity'] for s in settings]==[1,2]


def test_failure_retains_privacy_warning_and_no_synthetic_outputs(experiment,monkeypatch):
    path, _, _ = experiment
    def fail(self, parents):
        raise RuntimeError('fixture failure after private initialization')
    monkeypatch.setattr(Coordinator,'synthesize_children',fail)
    with pytest.raises(RuntimeError,match='fixture failure'):
        run(path)
    output = Path(json.loads(path.read_text())['output_dir'])
    assert json.loads((output/'failure_report.json').read_text())['status']=='aborted'
    assert (output/'edge-0/privacy_ledger.json').exists()
    assert not list(output.glob('synthetic_*.csv'))
