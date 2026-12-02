"""Column lists copied from learner/fac/wf.py (no side effects)."""
import json
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
GROUPS = {
    'packed': ['c_multi_te_share', 'c_max_te_tx', 'c_n_wallets_shared_tx', 'c_buys_per_wallet01', 'c_n_buy_tx01', 'pk_rugsh6h'],
    'tipfee': ['c_fee_sol', 'x_n_xfers', 'c_no_xfer_create', 'x_jito_tip', 'x_cu_price', 'x_cu_limit', 'nt_rugsh6h'],
    'wallet': ['c_w_prev_rugshare', 'c_w_with_rug', 'c_w_known_share', 'c_w_prev_rugs', 'c_w_prev_launches'],
    'amtcu': ['c_b01_round', 'x_cu', 'c_ata_first_share', 'c_cb_first_share', 'c_b01_top_share', 'c_b01_med', 'c_b01_n_ge1',
              'c_creator_left_sol', 'c_creator_pre_sol', 'x_n_keys', 'x_alt'],
}
TRALL = sum(GROUPS.values(), [])
TRALL = sum(GROUPS.values(), [])
