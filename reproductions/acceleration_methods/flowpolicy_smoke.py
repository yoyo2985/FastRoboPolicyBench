"""Official pointcloud FlowPolicy synthetic functionality, not Push-T adaptation."""
import argparse,json,sys,time
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.upstream/'FlowPolicy'))
    torch.manual_seed(42);torch.set_num_threads(4);start=time.perf_counter()
    result={'scope':'official pointcloud policy, random synthetic tensors, 1 update budget, CPU', 'trained_policy':False}
    try:
        from flow_policy_3d.policy.flowpolicy import FlowPolicy
        from omegaconf import OmegaConf
        model=FlowPolicy(shape_meta=OmegaConf.create({'action':{'shape':[2]},'obs':{'point_cloud':{'shape':[32,3]},'agent_pos':{'shape':[20]}}}),horizon=16,n_action_steps=2,n_obs_steps=2,down_dims=(32,64),diffusion_step_embed_dim=32,encoder_output_dim=32,pointcloud_encoder_cfg=OmegaConf.create(dict(in_channels=3,out_channels=32,use_layernorm=True,final_norm='layernorm',normal_channel=False)))
        obs={'point_cloud':torch.randn(2,2,32,3),'agent_pos':torch.randn(2,2,20)};actions=torch.randn(2,16,2)
        model.normalizer.fit({'point_cloud':obs['point_cloud'],'agent_pos':obs['agent_pos'],'action':actions},last_n_dims=1)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        loss,_=model.compute_loss({'obs':obs,'action':actions});loss.backward();optimizer.step()
        model.eval();torch.manual_seed(43)
        with torch.no_grad():out=model.predict_action(obs)['action']
        torch.save(model.state_dict(),a.output/'synthetic.pt');model.load_state_dict(torch.load(a.output/'synthetic.pt',weights_only=True))
        torch.manual_seed(43)
        with torch.no_grad():restored=model.predict_action(obs)['action']
        torch.testing.assert_close(out,restored,rtol=0,atol=0)
        result.update(status='VERIFIED',loss=float(loss.detach()),action_shape=list(out.shape),finite=bool(torch.isfinite(out).all()),parameters=sum(x.numel() for x in model.parameters()),checkpoint_reload=True)
    except Exception as e:
        import traceback
        result.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc())
    result['seconds']=time.perf_counter()-start;(a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()

