import numpy as np
import pytest

from bodily_joint_schur import JointSchur, joint_relative_residual, require_joint_accuracy


def test_streamed_schur_matches_full_joint_spd_in_nonorthogonal_coordinates():
    rng=np.random.default_rng(20270101)
    n=3; hcols=17; qcols=4; width=8
    th=np.array([[1.,.3,0.],[0.,1.2,.2],[.1,0.,.8]])
    tq=rng.normal(size=(n*qcols,n*qcols));tq=np.eye(n*qcols)+.07*tq
    ah=th.T@th+np.eye(n)*.8
    aq=tq.T@tq+np.eye(n*qcols)*2
    j=rng.normal(size=(n*hcols,n*qcols))*.025
    big_h=np.kron(np.eye(hcols),ah)
    full=np.block([[big_h,j],[j.T,aq]])
    assert np.linalg.eigvalsh(full).min()>0
    bh=rng.normal(size=(n,hcols));bq=rng.normal(size=(n,qcols))
    bank=np.empty_like(bh);calls=[]
    def aq_action(q,out):out[:]=(aq@q.ravel(order='F')).reshape(n,qcols,order='F')
    def ah_block(h,lo,hi,out):out[:]=ah@h
    def j_block(q,lo,hi,out):
        calls.append(hi-lo);assert hi-lo<=width
        out[:]=(j[lo*n:hi*n]@q.ravel(order='F')).reshape(n,hi-lo,order='F')
    def jt_block(h,lo,hi,out):
        out[:]+=(j[lo*n:hi*n].T@h.ravel(order='F')).reshape(n,qcols,order='F')
    def hsolve(rhs,out):out[:]=np.linalg.solve(ah,rhs)
    def bh_reader(lo,hi,out):out[:]=bh[:,lo:hi]
    def bank_reader(lo,hi,out):out[:]=bank[:,lo:hi]
    def bank_writer(lo,hi,h):bank[:,lo:hi]=h
    core=JointSchur(hcols,width,aq_action,j_block,jt_block,hsolve,bh_reader)
    qr=np.empty_like(bq); qw=np.empty_like(bq)
    hr=np.empty((n,width));hs=np.empty_like(hr)
    core.rhs(bq,qr,qw,hr,hs)
    reference_s=aq-j.T@np.linalg.solve(big_h,j)
    reference_rhs=bq.ravel(order='F')-j.T@np.linalg.solve(big_h,bh.ravel(order='F'))
    np.testing.assert_allclose(qr.ravel(order='F'),reference_rhs,rtol=1e-13,atol=1e-13)
    probe=rng.normal(size=bq.shape); action=np.empty_like(bq)
    core.action(probe,action,qw,hr,hs)
    np.testing.assert_allclose(action.ravel(order='F'),reference_s@probe.ravel(order='F'),rtol=1e-13,atol=1e-13)
    q=np.linalg.solve(reference_s,qr.ravel(order='F')).reshape(n,qcols,order='F')
    core.recover_h(q,hr,hs,bank_writer)
    direct=np.linalg.solve(full,np.r_[bh.ravel(order='F'),bq.ravel(order='F')])
    np.testing.assert_allclose(bank.ravel(order='F'),direct[:n*hcols],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(q.ravel(order='F'),direct[n*hcols:],rtol=1e-12,atol=1e-12)
    residual=joint_relative_residual(q=q,b_q=bq,h_columns=hcols,block_width=width,
        AQaction=aq_action,AH_block=ah_block,J_block=j_block,JT_block=jt_block,
        rhsH_reader=bh_reader,H_reader=bank_reader,q_residual=np.empty_like(bq),
        q_work=np.empty_like(bq),h_in=np.empty((n,width)),h_work=np.empty((n,width)),
        h_rhs=np.empty((n,width)))
    assert residual['relative']<1e-12 and require_joint_accuracy(residual,rtol=1e-8)
    assert max(calls)<=width and hcols not in calls
    # The exact conditional Q answer with H omitted is not a full joint fit.
    bank.fill(0)
    conditional=joint_relative_residual(q=q,b_q=bq,h_columns=hcols,block_width=width,
        AQaction=aq_action,AH_block=ah_block,J_block=j_block,JT_block=jt_block,
        rhsH_reader=bh_reader,H_reader=bank_reader,q_residual=np.empty_like(bq),
        q_work=np.empty_like(bq),h_in=np.empty((n,width)),h_work=np.empty((n,width)),
        h_rhs=np.empty((n,width)))
    with pytest.raises(ValueError,match='full joint residual'):
        require_joint_accuracy(conditional,rtol=1e-8)
    with pytest.raises(ValueError,match='full joint residual'):
        require_joint_accuracy({'relative':0.},rtol=1e-8)
    with pytest.raises(ValueError,match='inconsistent full joint residual'):
        require_joint_accuracy({'relative':0.,'h_relative_to_h_rhs':1.,
            'q_relative_to_q_rhs':0.,'h_residual_sq':1.,'q_residual_sq':0.,
            'h_rhs_sq':1.,'q_rhs_sq':0.,'joint_rhs_sq':1.},rtol=1e-8)


def test_alias_dtype_and_component_gate_with_tiny_q_rhs():
    n=1;width=8;bh=np.full((n,width),1e6);bq=np.array([[1e-10]])
    q=np.array([[1e-5+1e-10]]);out=np.zeros_like(q);work=np.zeros_like(q)
    hr=np.empty((n,width));hs=np.empty_like(hr)
    def aq(x,y):y[:]=x
    def ah(x,lo,hi,y):y[:]=x
    def j(x,lo,hi,y):y.fill(0)
    def jt(x,lo,hi,y):pass
    def solve(x,y):y[:]=x
    def reader(lo,hi,y):y[:]=bh[:,lo:hi]
    core=JointSchur(width,width,aq,j,jt,solve,reader)
    with pytest.raises(ValueError,match='alias'):
        core.action(q,out,q,hr,hs)
    with pytest.raises(ValueError,match='alias'):
        core.action(q,out,work,hr,hr)
    with pytest.raises(ValueError,match='float64'):
        core.action(q.astype(np.float32),out,work,hr,hs)
    with pytest.raises(ValueError,match='alias'):
        joint_relative_residual(q=q,b_q=bq,h_columns=width,block_width=width,
            AQaction=aq,AH_block=ah,J_block=j,JT_block=jt,rhsH_reader=reader,
            H_reader=reader,q_residual=out,q_work=bq,h_in=hr,
            h_work=hs,h_rhs=np.empty_like(hr))
    residual=joint_relative_residual(q=q,b_q=bq,h_columns=width,block_width=width,
        AQaction=aq,AH_block=ah,J_block=j,JT_block=jt,rhsH_reader=reader,
        H_reader=reader,q_residual=out,q_work=work,h_in=hr,
        h_work=hs,h_rhs=np.empty_like(hr))
    assert residual['relative']<1e-8
    assert residual['q_relative_to_q_rhs']>1
    with pytest.raises(ValueError,match='full joint residual'):
        require_joint_accuracy(residual,rtol=1e-8)
    zero={'relative':1e-7,'h_relative_to_h_rhs':0.,'q_relative_to_q_rhs':1e-7,
          'h_residual_sq':0.,'q_residual_sq':1e-14,'h_rhs_sq':0.,
          'q_rhs_sq':0.,'joint_rhs_sq':0.}
    with pytest.raises(ValueError,match='full joint residual'):
        require_joint_accuracy(zero,rtol=1e-8)
    zero.update(relative=0.,q_relative_to_q_rhs=0.,q_residual_sq=0.)
    assert require_joint_accuracy(zero,rtol=1e-8)
