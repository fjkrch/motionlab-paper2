"""Build or verify the evidence map after running the analysis scripts. Python 3.10+.

python map_claims.py --archives path/to/outputs
python map_claims.py --archives path/to/outputs --check
python map_claims.py --archives path/to/outputs --members R5.4

All analysis paths are relative to this file. Archive names are relative to
--archives. A source set is the anchor plus the additional patterns in its ZIP.
Follow related_ids for upstream data and cross-archive links. Exact member
names and hashes are available via --members ID (or --members all).
SHA-256 is calculated on uncompressed bytes. The fast pass reads each selected
member up to 2 MiB and uses internal manifests for larger ones. --rehash reads
even the large selected members. The set digest hashes UTF-8 lines sorted by
member name, each consisting of digest, two spaces, member name and LF.
The map validates file links, selected result rows and cohort joins. It does
not run the underlying analyses or authenticate archives against a third party.
"""
import argparse
import csv
import fnmatch
import hashlib
import io
import json
import sys
import zipfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT = BASE / 'MotionLab_Evidence_Map_v5.csv'
A, B, P, H = 'AD-A-E2', 'Mechanism-Attention', 'Mechanism-Prediction', 'Mechanism-Audit'
U, D, C, G = 'AR-vs-H-Evidence', 'AD-D', 'AD-C', 'Generalization-Evidence'
def require(ok, label):
    if not ok:
        raise ValueError(label)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def records(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))

class Inputs:
    def __init__(self, args, stack):
        self.args, self.stack = args, stack
        self.refs, self.hashes, self.read = {}, {}, set()

    @lru_cache(None)
    def archive(self, code):
        z = self.stack.enter_context(zipfile.ZipFile(self.args.archives / f'MotionLab-{code}.zip'))
        require(len(z.namelist()) == len(set(z.namelist())), f'Duplicate ZIP name in {code}')
        self.refs[code] = {}
        if code != C:
            manifest = {U:'SHA256SUMS.txt', G:'Checksums-Evidence.txt'}.get(code, 'SHA256SUMS')
            for line in z.read(manifest).decode('utf-8-sig').splitlines():
                if line.strip():
                    sha, name = line.split(maxsplit=1)
                    self.refs[code][name] = sha
        return z

    def sha(self, code, name):
        key = code, name
        if key not in self.hashes:
            z = self.archive(code)
            info = z.getinfo(name)
            h = self.refs[code].get(name)
            require(h or code == C, f'Missing manifest entry {key}')
            if self.args.rehash or not h or info.file_size <= 2**21:
                hasher = hashlib.sha256()
                with z.open(name) as f:
                    for block in iter(lambda: f.read(2**20), b''):
                        hasher.update(block)
                require(not h or h == hasher.hexdigest(), f'Hash mismatch {key}')
                h = hasher.hexdigest()
                self.read.add(key)
            self.hashes[key] = h
        return self.hashes[key]

    def data(self, code, name):
        self.sha(code, name)
        return self.archive(code).read(name)

    def members(self, code, patterns):
        z = self.archive(code)
        names = set()
        for pattern in patterns.split():
            glob, _, n = pattern.partition('#')
            found = fnmatch.filter(z.namelist(), glob)
            require(len(found) == int(n or 1), f'{code} {glob} found {len(found)}, expected {n or 1}')
            names.update(found)
        return {name:self.sha(code, name) for name in sorted(names)}

def joins(src):
    """Trace forecast IDs and model file digests through the two source studies."""
    mixed = records((BASE / 'paired/tables/mixed_rows.csv').read_bytes())
    route = records((BASE / 'paired/tables/routes_rows.csv').read_bytes())
    wr = {r['model_id']:r for r in route if r['group'] == 'WR'}
    old = {(r['weight_sha256'],r['slot']):r for r in mixed if r['radius']=='1'}
    cols = ['seed','method','arch','a','p']
    key = lambda r: tuple(r[k] for k in cols)
    groups = []
    for co, size in [('old',384),('new',192)]:
        ids = {r['model_id']:r for r in records(src.data(P, f'sealed/{co}/ids.csv'))}
        pairs = records(src.data(P, f'evidence/{co}_pairing.csv'))
        require(len(ids)==len(pairs)==size and {r['model_id'] for r in pairs}==set(ids), co)
        seen = set()
        for p in pairs:
            i = ids[p['model_id']]
            if co == 'old':
                r = old[p['weights_sha'],p['slot']]
                require(src.sha(A, 'raw/'+r['label']+'/train/2400.pt') == p['weights_sha'], p)
            else:
                r = wr[p['original_id']]
                part = i['method']+'_'+i['group'][-2:]
                prefix = 'raw/cal_'+part+'/'
                m = json.loads(src.data(B, prefix+'manifest.json'))
                require(m['source']==r['weight_sha256']==src.sha(B, 'raw/fit_'+part+'/model.pt'), p)
                require(m['files']['model.pt']==p['weight_sha256']==src.sha(B,prefix+'model.pt'), p)
                require(m['slots'][int(p['slot'])]==int(r['slot']) and m['group']=='WR', p)
            require(key(r)==key(i) and key(i) not in seen, p)
            seen.add(key(i))
        groups.append({k[0] for k in seen})
    require(len(groups[0])==len(groups[1])==24 and groups[0].isdisjoint(groups[1]), 'Cohort overlap')
    for table in ['sensor/results/provenance.csv','paired/tables/members.csv']:
        for r in records((BASE/table).read_bytes()):
            code = r['archive'].removeprefix('MotionLab-').removesuffix('.zip')
            require(src.sha(code,r['member'])==r['sha256'], r['member'])
    for r in records((BASE/'noise/integrity.csv').read_bytes()):
        require(src.sha(P,'out/main/'+r['shard']+'.npz')==r['eval_sha'],r['shard'])
        require(src.sha(P,'sealed/'+r['cohort']+'/forecast.npz')==r['forecast_sha'],r['cohort'])

def build(src):
    rows, details = [], {}
    def add(ref, topic, state, units, estimand, note, code, sources, script, result, count,
            fields, related='', **filters):
        selected = src.members(code,sources) if code else {}
        details[ref] = selected
        anchor = sources.split()[0] if code else ''
        archive = f'MotionLab-{code}.zip' if code else ''
        data = src.data(code,anchor) if result=='@' else (BASE/result).read_bytes()
        rec = records(data)
        for col, val in filters.items():
            rec = [r for r in rec if r[col] in val.split('|')]
        require(len(rec)==count, f'{ref} selected {len(rec)} rows, expected {count}')
        def display(x):
            try:
                return format(float(x),'.7g')
            except ValueError:
                return x
        values = [' / '.join(display(r[k]) for k in fields.split()) for r in rec]
        seq = ''.join(f'{h}  {n}\n' for n,h in selected.items())
        rows.append(dict(claim_id=ref,topic=topic,state=state,independent_units=units,estimand=estimand,
            interpretation=note,result=(archive+'!'+anchor if result=='@' else result),
            select_rows=' AND '.join(f'{k}={v}' for k,v in filters.items()) or 'all',
            n_rows=count,fields=' / '.join(fields.split()),values_in_file_order=' | '.join(values) if count<=16 else 'See result table',
            replay_script=script,related_ids=related,archive=archive,anchor_member=anchor,
            additional_members_with_counts=' '.join(sources.split()[1:]),member_count=len(selected),
            anchor_sha256=selected.get(anchor,''),member_set_sha256=digest(seq.encode()) if seq else '',
            result_sha256=digest(data),script_sha256=digest((BASE/script).read_bytes())))

    paired, root, noise, app = 'paired/paired.py','roots/root_control.py','noise/noise.py','sensor/applications.py'
    mix, rt, sn = '24 paired mixed-mask seeds','24 paired routing seeds','12 paired training seeds'
    pt, rr, sr = 'paired/tables/', 'roots/results/', 'sensor/results/'
    none = 'Deterministic calculation'
    add('R4.1','Training design','Locked schedule',mix,'Allocated parameters and active gradients across 2,400 updates',
        '384 mixed and 384 fixed fits share seed blocks. Four pilot seeds set the update count.',
        A,'protocol_lock.json pilot/selected.json pilot/white_gate_2400.csv pilot.py model.py runtime.py stage.py network.py raw/A_*/train/slots.csv#16 raw/A_*/train/radii.npy#16 raw/A_*/train/2400.pt#16',
        paired,pt+'training_slots.csv',768,'seed method arch p steps allocated nonzero_gradient_first100 wide')
    add('R4.2','Mask, exposure and interaction','Six locked contrasts',mix,'M, T and J in target Q3 percentage points (pp)',
        'Equal cell weights within seed. Two-sided Student intervals at 1-0.05/6. Raw differences use Q3 units.',
        A,'tables/A_contrasts.csv tables/A_seed_pooled.csv tables/A_arms.csv raw/A_*/ids.csv#16 raw/A_*/plus.npy#16 raw/A_*/minus.npy#16 color_eval.py A_clearance.json',
        paired,pt+'mixed_primary.csv',6,'a endpoint mean lo hi raw_mean','R4.1')
    add('R4.3','Smooth arm signs','Separate locked family',mix,'Y at each mask by operator, recipe and exposure',
        'All eight short and wide mean pairs straddle zero. Individual intervals use 1-0.05/16.',
        A,'tables/A_arms.csv tables/A_contrasts.csv',paired,pt+'mixed_arms.csv',16,'method arch p radius mean lo hi','R4.2',a='0.8')
    add('R4.4','Individual sign counts','Descriptive',mix,'Signs of finite estimates in each seed block',
        '183 of 192 smooth checkpoints cross zero. All 192 shift upward. All alternating estimates stay negative.',
        A,'tables/A_arms.csv',paired,pt+'mixed_observed_signs.csv',16,'a method arch p neg_to_pos both_negative positive_shift','R4.2')
    add('R4.5','Seed bootstrap','Sensitivity',mix,'Studentized bootstrap and leave-one-seed-out estimates',
        '50,000 complete seed resamples. Raw and normalized scales are proportional within target.',
        A,'tables/A_seed_pooled.csv',paired,pt+'mixed_primary.csv',6,'a endpoint boot_lo boot_hi loo_seed_min loo_seed_max','R4.2')
    add('R4.6','Cell exclusions','Exploratory',mix,'Omit one operator and recipe combination at a time',
        'Method and architecture identify the omitted combination.',A,'tables/A_arms.csv',paired,pt+'mixed_effects.csv',24,
        'a endpoint method arch mean','R4.2',scope='omit',endpoint='M|T|J')
    add('R4.7','Alternative scales','Sensitivity',mix,'White audit normalization G and central 16 output positions',
        'The input covariance is unchanged in the crop.',A,'tables/A_arms.csv raw/A_*/audit.npy#16',
        paired,pt+'mixed_alternative_scales.csv',12,'a endpoint scale mean lo hi','R4.2')

    add('R4.8','Higher moments','Archived quality diagnostic','12 mixed-study seeds',
        'Classifier accuracy, skew and excess kurtosis of generated samples',
        'Quality failures limit inference on non-Gaussian targets.',
        A,'tables/E2_quality_summary.csv tables/E2_generated.csv tables/E2_references.csv quality.py',
        'map_claims.py','@',64,'a dist space method arch radius accuracy skew excess nominal_reject',dist='skew|symmetric',reference='generator')
    add('R2.1','Population linear Flow','Independent reconstruction',none,'Exact covariance response after 32 Euler steps',
        'One kernel per time. Radius pairs match either one layer or the maximum reach of two layers. No fitted weights.',
        None,'',root,rr+'linear_population.csv',4,'a short wide short20 wide20 short80 wide80 M T J')
    add('R2.2','Affine Flow training','Exploratory CPU fits',mix,'96 convolutional fits with centering and a tangent activation',
        'Original initial parameters and schedules. Explicit and factored implementations checked per shard.',
        A,'model.py runtime.py raw/A_flow_conv_*/train/0.pt#4 raw/A_flow_conv_*/train/radii.npy#4 raw/A_flow_conv_*/train/slots.csv#4',
        'roots/matched.py',rr+'affine_qa.csv',4,'shard updates initial_value initial_gradient final_value final_gradient','R4.1')
    add('R2.3','Affine and neural comparison','Exploratory',mix,'Exact affine response and paired neural minus affine differences (pp)',
        'Only the low-exposure smooth pair crosses zero in the affine fit. Use the four saved affine weight files.',
        A,'tables/A_arms.csv','roots/compare.py',rr+'affine_effects.csv',14,
        'a effect affine affine_lo affine_hi neural_conv conv_diff attn_diff','R2.2 R1.1',effect='short20|wide20|short80|wide80|M|T|J')
    add('R2.4','Shared innovations','Sensitivity',mix,'Affine response on 2,048 common paired inputs versus exact moments',
        'Reuses the evaluation and white calibration streams.',A,'draws.py tables/covariance/A_flow_conv_*.npz#4',
        'roots/sensitivity.py',rr+'affine_crn_effects.csv',6,'a effect exact shared diff_shared diff_shared_lo diff_shared_hi','R2.3',effect='M|T|J')
    add('R1.1','White covariance root','Exploratory',mix,'Measured minus predicted M or J (pp) per output crop',
        'CAL and AUDIT each supply 4,096 white draws. Full input remains in both cases. Pointwise 95% intervals.',
        A,'tables/A_arms.csv tables/covariance/A_*.npz#16 raw/A_*/cal.npy#16 raw/A_*/audit.npy#16 raw/A_*/calibration.json#16',
        root,rr+'root_effects.csv',8,'crop a effect measured predicted audit_predicted residual residual_lo residual_hi','R4.2',
        effect='M|J',method='all',arch='all')
    add('R1.2','Root arm signs','Descriptive',mix,'Smooth full-length individual cell means (pp)',
        'The fitted root recovers all 16 mean signs on H. It uses white data specific to each trained map.',
        A,'tables/A_arms.csv',root,rr+'root_effects.csv',16,'method arch effect measured predicted residual','R1.1',
        crop='0',a='0.8',method='ddpm|flow',arch='conv|transformer',effect='short20|wide20|short80|wide80')
    add('R1.3','Cell residuals','Exploratory',mix,'Measured minus fitted root prediction by cell (pp)',
        'Residuals with opposite signs can cancel when pooled.',A,'tables/A_arms.csv',root,rr+'root_effects.csv',16,
        'a method arch effect residual residual_lo residual_hi','R1.1',crop='0',method='ddpm|flow',arch='conv|transformer',effect='M|J')

    oracle='roots/oracle.py'
    add('R1.4','White fidelity','Exploratory',mix,'Relative error and cross-mask gap from independent white audit',
        'Both white-root predictions are shown for every arm. The white audit measures ordinary target fit.',
        A,'tables/A_arms.csv tables/covariance/A_*.npz#16',oracle,rr+'audit_arm.csv',32,
        'a method arch p radius Y cal_root audit_root white_q_ratio rel_cov_pct gap_pct','R1.1')
    add('R1.5','Lag decomposition','Exploratory',mix,'Additive lag components for the calibration root and paired audit quality effects',
        'These components apply to the linear surrogate only.',A,'tables/A_arms.csv tables/covariance/A_*.npz#16',
        oracle,rr+'audit_summary.csv',36,'a key stat mean lo hi','R1.4')
    add('R2.5','Gaussian conditional mean','Additional analytical control',none,'Optimal local update in the training law, fixed radius',
        'No cross-mask sharing. The target root uses the full sequence. b=31 allows all inputs.',
        None,'',oracle,rr+'gaussian.csv',14,'a method b Y lag2 lag3 rel_cov_pct white_q_ratio')
    add('R4.9','Fixed-mask checks','Reference only',mix,'Wide-only intervention and separate short versus wide refits on smooth targets',
        'Each row is a seed-by-recipe-by-operator value.',A,'tables/A_arms.csv',oracle,rr+'anchors.csv',96,
        'seed method arch wide_only_change separately_trained','R4.1')
    add('R3.20','Two-mode calibration','Exploratory',rt,'Covariance error relative to target per white calibration arm',
        'Only W and R in two-mode training. This calibration is distinct from the original mixed-mask audit.',
        B,'raw/cal_*/white.npz#8 raw/cal_*/ids.csv#8 raw/cal_*/manifest.json#8',oracle,rr+'routing_white.csv',384,
        'a method seed p mode rel_cov_pct white_q_ratio','R5.12')
    add('R3.21','Destination arms by schedule','Exploratory',rt,'Smooth Y at W, R and S with both curricula',
        'S is out of training for two-mode fits.',B,'tables/responses.csv',paired,pt+'routes_effects.csv',24,
        'group method p endpoint mean lo hi',a='0.8',endpoint='W|R|S',method='flow|ddpm',p='0.2|0.8')
    smooth = dict(a='0.8',group='five',method='all')
    add('R3.1','Attention intervention','Locked estimate',rt,'(W-S)-(W0-S0) on the smooth target (pp)',
        'The count reference changes both mass level and input dependence. Exposure p counts W and W0 together.',
        B,'tables/primary02.json protocol2.json eval2.json approval2.json routes.py evaluate.py raw/fit_*/routes.npy#8 raw/fit_*/model.pt#8 raw/color_*/ids.csv#8 raw/color_*/q.npy#8 raw/color_*/sample.npy#8',
        paired,pt+'routes_effects.csv',1,'endpoint mean lo hi','',status='locked_estimation')
    def route(k,topic,ep,n,note,source='tables/paired_seeds.csv'):
        add(k,topic,'Descriptive',rt,'Smooth five-route contrasts (pp) by exposure and paired change',note,
            B,source,paired,pt+'routes_effects.csv',n,'endpoint p mean lo hi','R3.1',**smooth,endpoint=ep)
    route('R3.2','Effect of the destination','W-R|W-S|S-R',12,
          'W-S changes sign across exposures. The decomposition concerns complete trajectories.', 'tables/responses.csv')
    route('R3.3','Reassigned mass','W-Wperm|S-Sperm|I_perm',12,
          'One nonzero cyclic shift per seed. A near-zero pooled effect cannot establish equivalence.',
          'tables/paired_seeds.csv evaluate.py')
    route('R3.4','Alternative references','W0-S0|I_0|I_mean|I_white',16,
          'The pooled count interaction is locked. Other estimates are comparisons of distinct interventions.',
          'tables/gate_level.csv raw/color_*/gmean.npy#8')
    add('R3.5','Training schedules','Post hoc',rt,'Five-route minus two-route change in M and J (pp)',
        'Several route frequencies change together.',B,'tables/responses.csv run02.py',paired,
        pt+'routes_curriculum_difference.csv',8,'a endpoint mean lo hi','R3.1',method='all')
    add('R3.6','Recipe breakdown','Descriptive',rt,'W-S and shuffle interaction by recipe (pp)',
        'Intervals use the 98.75% reporting level without simultaneous subgroup coverage.',
        B,'tables/responses.csv',paired,pt+'routes_effects.csv',12,'method endpoint p mean lo hi','R3.2 R3.3',
        a='0.8',group='five',method='flow|ddpm',p='0.2|0.8|pooled',endpoint='W-S|I_perm')

    add('R3.7','White covariance overlap','Development gate failed','Four development seeds',
        'Number of eligible comparisons by penalty level',
        'No eligible comparison among 128 assessments. The planned effect was left unestimated.',
        B,'tables/selection04.csv tables/gate04.json protocol4.json','map_claims.py','@',4,
        'penalty passed seen mean_gap all_smooth_cells','R5.6')
    add('R3.8','Exposure interaction','Exploratory',rt,'J in each training schedule on the smooth target (pp)',
        'W exposure differs between schedules even at common p.',B,'tables/responses.csv',paired,
        pt+'routes_effects.csv',2,'group mean lo hi','R3.5',a='0.8',p='0.8-0.2',method='all',endpoint='W-R')
    add('R5.1','Matched input energies','Algebraic example',none,'Expected Q3 for three linear maps',
        'Identity preserves the probe match. Normalized adjacent sums and differences give opposite responses.',
        A,'tables/analytic_inputs.csv', 'map_claims.py','@',3,'map White AR(+0.4) D')
    add('R5.2','Affine identification','Constructive example',none,'Exact raw effects and worst-case absolute error lower bound',
        'The endpoints use unrestricted orthogonal rotations. The two examples preserve the support radii. See theory() for integer checks.',
        None,'',noise,'noise/analytic.csv',2,'probe m0 m1 lower_bound_MAE unrestricted_min unrestricted_max')
    add('R5.3','Orientation change','Paired diagnostic',mix,'H versus sign-modulated H, shift and residual (pp)',
        'Fresh paired evaluation on the same 384 fits. The finite residual combines two measured interventions.',
        P,'sealed/old/ids.csv sealed/old/forecast.npz out/orientation/*.npz#16 out/orientation/*.json#16 protocol.json',
        noise,'noise/phase.csv',8,'a metric estimate lo hi','R4.2 R5.2',metric='M_H|M_OHO|shift|phase_residual')
    add('R5.4','Forecast lineage','Local seals', '24 mixed and 24 disjoint routing seeds',
        'Frozen predictions, 100 directions and stored Q3 replay at stride 96',
        'Local timestamps order the artifacts. No independent timestamp authority. Original fits had been evaluated on H.',
        P,'protocol.json bank.json candidate_bank.npz sealed/[no]*/seal.json#2 sealed/[no]*/forecast.npz#2 sealed/[no]*/ids.csv#2 evidence/old_pairing.csv evidence/new_pairing.csv out/main/*.npz#24 out/main/*.json#24 measure.py newcal.py source.py',
        noise,'noise/integrity.csv',24,'cohort shard slots n_pairs q3_replay_max_error','R4.1 R3.1')
    primary = dict(cohort='old',family='Far+Nonstationary',draws='4096')
    add('R5.5','Primary forecast accuracy','Locked MAE',mix,'Comparator minus quadratic absolute error (pp), 50 held-out directions',
        'The designated advantage over both baselines failed. Paired intervals use 98.75% coverage.',
        P,'summary/primary_vectors.csv tables/accuracy.csv protocol.json',noise,'noise/contrasts.csv',2,
        'contrast estimate lo hi coverage','R5.4 R5.6',**primary,metric='MAE',contrast='ridge_map_minus_quadratic|zero_minus_quadratic')
    add('R5.6','Joint multiplicity','Archived decision','24 seeds per measured endpoint',
        'Holm adjustment over four hypotheses, with the stopped gate assigned 1',
        'Only the original forecast cohort contributes to this family. The gate that stopped has no estimate.',
        H,'final/holm.csv inference.py','map_claims.py','@',4,'id status mean p_for_holm holm holm_reject','R3.1')
    add('R5.7','Forecast methods','Descriptive',mix,'Primary and full-panel MAE (pp) at 4,096 calibration draws',
        'All includes high-signal directions. Pathwise also uses gradients.',P,'tables/accuracy.csv gradient/old_*.npz#16',
        noise,'noise/forecasts.csv',16,'family method estimate','R5.4',cohort='old',family='Far+Nonstationary|All',draws='4096',metric='MAE')
    add('R5.8','Signal and measurement noise','Exploratory',mix,'Half-product signal, quarter squared half-difference noise (pp squared), and ratio',
        'Signal is weak in the primary panel. Use the suffix _all for the all-pairs sensitivity analysis.',
        P,'sealed/old/forecast.npz',noise,'noise/noise.csv',15,'family metric estimate lo hi','R5.4',
        cohort='old',family='Mixed|Long|Far|Nonstationary|Far+Nonstationary',metric='signal2|noise2|SNR')
    add('R5.9','Squared error correction','Exploratory',mix,'Observed, split-product and all-pairs risk in pp squared',
        'The same subtraction cancels from paired squared-loss contrasts. It cannot correct absolute error.',
        P,'tables/accuracy.csv',noise,'noise/forecasts.csv',9,'method metric estimate lo hi','R5.4',
        **primary,method='zero|ridge_map|quadratic',metric='observed_mse|split_mse|all_pairs_mse')
    add('R5.10','White calibration','Exploratory',mix,'Slope through zero and squared change to next nested prefix',
        'Prefixes overlap. No forecast is recalibrated.',P,'sealed/old/forecast.npz',noise,'noise/calibration.csv',10,
        'draws method metric estimate lo hi','R5.4',cohort='old',family='Far+Nonstationary',
        method='ridge_map|quadratic',metric='slope_through_zero|squared_change_when_doubling')
    add('R5.11','Attention replication','Separate replication',rt,'Comparator minus quadratic errors, 256 pairs per direction',
        '192 W/R fits from the routing study. The 98.75% MAE intervals do not add tests to the original Holm family.',
        P,'evidence/new_pairing.csv sealed/new/forecast.npz',noise,'noise/contrasts.csv',4,'contrast metric estimate lo hi coverage',
        'R5.4 R5.12',cohort='new',family='Far+Nonstationary',draws='4096',metric='MAE|split_mse',contrast='ridge_map_minus_quadratic|zero_minus_quadratic')
    add('R5.12','Attention model crosswalk','Identity check',rt,'Original W/R model IDs and slots',
        'The calibration manifests link the W/R-only weight bundles to their original 48-slot fits. joins() checks all mappings.',
        B,'protocol2.json raw/cal_*/manifest.json#8 raw/cal_*/model.pt#8 raw/fit_*/model.pt#8','map_claims.py',
        pt+'routes_rows.csv',192,'model_id slot weight_sha256','R3.1',group='WR')
    add('R5.13','Directional geometry','Descriptive',mix,'Expected differences in input Q1, Q2 and Q3',
        'The same 100 directions are used in both cohorts. Q1 and Q3 are matched in expectation.',
        P,'candidate_bank.npz bank.json',noise,'noise/directions.csv',100,'index_0 family input_Q1 input_Q2 input_Q3','R5.4',cohort='old')
    add('R5.14','Fixed-radius forecasts','Earlier comparison',sn,'Central slope MAE at step 0.25, normalized by own white Q3',
        'Individual model sensitivity uses a different denominator and estimand from mask contrasts.',
        U,'arh/synth/deliver/response_means.csv arh/synth/deliver/iid_predictions.csv arh/synth/deliver/predictor_by_cohort.csv',
        noise,'noise/earlier_ar.csv',10,'metric method estimate lo hi',metric='A025|H025')

    add('R5.15','Forecast precision','Exploratory',mix,'Split-product risk at each white calibration budget (pp squared)',
        'The primary panel uses a fixed number of evaluation pairs at all three budgets.',
        P,'tables/accuracy.csv',noise,'noise/forecasts.csv',6,'draws method estimate lo hi','R5.9',
        cohort='old',family='Far+Nonstationary',method='quadratic|ridge_map',metric='split_mse')
    add('R5.16','Paired squared-risk difference','Exploratory',mix,'Comparator minus quadratic split risk (pp squared)',
        'A change in loss function cannot reverse the original MAE decision.',
        P,'tables/accuracy.csv',noise,'noise/contrasts.csv',2,'contrast estimate lo hi','R5.9',**primary,
        metric='split_mse',contrast='ridge_map_minus_quadratic|zero_minus_quadratic')
    add('R6.1','UCI HAR','Aggregation sensitivity',sn,'Flow attention, intact minus surrogate, six activities',
        'Equal-weight activity ratios and a ratio after pooling place different weights on low-energy activities.',
        U,'arh/domains/old_har/domain_seeds.csv',app,sr+'har_aggregation.csv',4,'estimand mean lo hi')
    add('R6.2','UCI HAR denominators','Descriptive',sn,'Raw response D and white roughness Q by activity',
        'Activity ratios are averaged within seed.',U,'arh/domains/old_har/domain_seeds.csv',app,
        sr+'har_activities.csv',6,'label Q_intact D_intact Q_surrogate D_surrogate contrast','R6.1')
    add('R6.3','MotionSense','Aggregation sensitivity',sn,'AR roughness reduction (%) and changes in spectral and peak errors',
        'The pooled ratio and equal-weight activity estimates have opposite signs. Fidelity errors come from archived group summaries.',
        U,'arh/domains/motion/domain_seeds.csv arh/domains/motion/fidelity_groups.csv',app,sr+'motion.csv',4,
        'method arch mean local psd peak')
    add('R6.4','WISDM fidelity','Gate failed',sn,'Primary fidelity tests with upper bound below zero',
        'Only 3 of 64 tests cleared. The reported response cannot establish fidelity.',
        D,'evidence/d4_fidelity.csv fidelity_seal.json',app,sr+'wisdm_tests.csv',3,'op method arm radius group metric upper',cleared='True')
    add('R6.5','WISDM radius comparison','Separate fits',sn,'Wide minus short in intact minus surrogate response, averaged over operators',
        'Training used different parameter slots at the two radii. G uses white output and Y3 uses training roughness.',
        D,'evidence/d5_paired_seeds.csv response.py d?/results/wconv?/train.json#2 d?/results/wattn?/train.json#2',app,
        sr+'wisdm.csv',12,'method group measure mean lo hi','R6.4')
    tasks = '35 tasks with eight resets per task'
    add('R6.6','LIBERO','Held-out task summaries',tasks,'Task mean effect and task MAEs in units of 1e-6',
        'Task means and errors recomputed from episodes and forecasts. Intervals come from the archived task analysis.',
        C,'C_VLA/deliver/evaluation/E4_episodes.csv C_VLA/deliver/evaluation/tasks.csv C_VLA/deliver/evaluation/contrasts.csv C_VLA/deliver/evaluation/summary.csv',
        app,sr+'libero.csv',4,'model direction effect lo hi score zero scalar ridge other scene_r','R6.7',direction='A|H')
    add('R6.7','LIBERO restoration eligibility','Archived development screen','12 tasks with two episodes per task',
        'Direction-specific screen using two halves of 32 paired draws',
        'Both H screens failed and both A screens passed.',U,'arh/analysis/forecast_lock.json arh/analysis/r3prep.py',app,
        sr+'libero.csv',4,'model direction screen_mean screen_passed',direction='A|H')
    add('R6.8','LIBERO lag comparison','Archived interval',tasks,'P minus A, original units',
        'The task-level interval lies within the archived margin for SmolVLA only.',
        C,'C_VLA/deliver/evaluation/P_minus_A.csv',app,sr+'libero_lag.csv',2,'model estimate lo hi margin inside','R6.6',design='tasks')
    add('R6.9','PushT','Paired closed-loop outcome','200 paired resets',
        'AR minus white success (pp), conservative interval and exact McNemar p',
        'Six gains and five losses. The interval includes zero.',G,'push/deliver/out/closed_episodes.csv push/deliver/out/closed_summary.json',
        app,sr+'pusht.csv',1,'white AR shared AR_only white_only neither pp lo hi McNemar')
    add('R6.10','LIBERO adjusted contrasts','Archived secondary family',tasks,
        'Comparator minus score MAE in original units for H',
        'All eight estimates favor the comparator. Seven pass the archived Holm test, with pi versus ridge the exception.',
        C,'C_VLA/deliver/evaluation/contrasts.csv C_VLA/deliver/evaluation/inference.json','map_claims.py','@',8,
        'model endpoint estimate p_holm holm_pass','R6.6',direction='H',design='tasks',scale='raw',
        endpoint='zero_minus_score|scalar_minus_score|ridge_minus_score|other_score_minus_score')
    require(len(rows)==len(details) and all(set(r['related_ids'].split())<=details.keys() for r in rows),'Broken links')
    return rows,details

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--archives',type=Path,required=True)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--rehash',action='store_true',help='Stream even the large referenced members')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--members',metavar='ID',help='Print exact sources for one ID or all to stdout')
    mode.add_argument('--check',action='store_true',help='Compare against the existing map without writing')
    args = p.parse_args()
    with ExitStack() as stack:
        src = Inputs(args,stack)
        joins(src)
        rows, details = build(src)
        if args.members:
            require(args.members in details or args.members=='all','Unknown claim ID')
            w = csv.writer(sys.stdout,lineterminator='\n')
            w.writerow(['claim_id','archive','member','sha256','hash_source'])
            for r in rows:
                ref = r['claim_id']
                if args.members in ('all',ref):
                    code = r['archive'].removeprefix('MotionLab-').removesuffix('.zip')
                    for name,h in details[ref].items():
                        w.writerow([ref,r['archive'],name,h,'computed' if (code,name) in src.read else 'manifest'])
            return
        buf = io.StringIO(newline='')
        w = csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        output = buf.getvalue().encode()
        if args.check:
            require(args.out.read_bytes()==output,'Map differs from current inputs')
        else:
            require(args.out.suffix.lower()=='.csv','Expected CSV destination')
            args.out.write_bytes(output)
        print(f'{len(rows)} claims, {len(src.refs)} archives, {len(src.hashes)} unique members: '
              f'{len(src.read)} rehashed, {len(src.hashes)-len(src.read)} manifest-only')

if __name__=='__main__':
    main()
