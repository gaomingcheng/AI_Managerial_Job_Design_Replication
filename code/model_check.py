"""Symbolic checks for Appendix A. Requires sympy."""
import sympy as s

a,G,P,pi,kappa,b0,bF,bS,dF,dM,K_FM,K_MS=s.symbols(
    'a G P pi kappa b0 bF bS dF dM K_FM K_MS', positive=True)
bM=b0+pi*P-kappa*G
x=(K_FM+a*(bF-bM))/dF
y=(K_MS+a*(bM-bS))/dM
D=(x,y-x,1-y)
assert s.simplify(sum(D)-1)==0
expected=pi*(1/dF+1/dM)
assert s.simplify(s.diff(D[1],a,P)-expected)==0
assert s.simplify(s.diff(D[1],a,G)+kappa*(1/dF+1/dM))==0
for j in range(3):
    u,eta,v,tau,rho,I,R=s.symbols('u eta v tau rho I R',real=True)
    U=(u+eta*a)*I-I**2/2+(v+tau*a+rho*D[j])*R-R**2/2
    assert s.hessian(U,(I,R))==-s.eye(2)
    star=s.solve((s.diff(U,I),s.diff(U,R)),(I,R))
    assert s.simplify(s.diff(star[R],a)-tau-rho*s.diff(D[j],a))==0
# Equal rates move both cutoffs without changing the middle share.
case={dF:1,dM:1,bF:3,bS:1,b0:2,P:0,G:0,K_FM:s.Rational(1,4),K_MS:s.Rational(3,4)}
assert s.diff(D[1],a).subs(case)==0
assert (x.subs(case).subs(a,s.Rational(1,10))) < (y.subs(case).subs(a,s.Rational(1,10)))
print('Validated share accounting, cross-partials, unique effort choices, and equal-rate special case.')

# Discrete contrast separates the two arrangements even when the intermediate
# configurations have an ambiguous ordering.
q = s.diff(D[1], a)
opposite = q.subs({G:0, P:1}) - q.subs({G:1, P:0})
assert s.simplify(opposite - (pi+kappa)*(1/dF+1/dM)) == 0
assert s.simplify(q.subs({G:1, P:1}) - q.subs({G:0, P:0})
                  - (pi-kappa)*(1/dF+1/dM)) == 0
print('Validated the four-configuration comparison and the two intermediate configurations.')
