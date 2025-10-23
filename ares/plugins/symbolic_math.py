
import sympy as sp
from typing import Any, Dict
from ..core import Plugin, Result

class SymbolicMathPlugin(Plugin):
    name = "Symbolic Math"
    domain = "Mathematics"
    purposes = ["Simplify", "Solve", "Derive"]

    def ui_params(self, st):
        st.subheader("Symbolic Math Parameters")
        mode = st.selectbox("Mode", ["simplify", "solve", "differentiate", "integrate", "series"])
        expr = st.text_area("Expression (SymPy syntax)", "sin(x)**2 + cos(x)**2")
        var = st.text_input("Variable", "x")
        return {"mode": mode, "expr": expr, "var": var}

    def run(self, user_text: str, params: Dict[str, Any], memory: Dict[str, Any]) -> Result:
        mode = params.get("mode","simplify")
        expr_txt = params.get("expr","0")
        var = sp.symbols(params.get("var","x"))
        expr = sp.sympify(expr_txt)

        if mode=="simplify":
            out = sp.simplify(expr)
            return Result(text=f"Simplified: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if mode=="solve":
            sol = sp.solve(sp.Eq(expr, 0), var, dict=True)
            return Result(text=f"Solutions: {sol}", data={"solutions": str(sol)})
        if mode=="differentiate":
            out = sp.diff(expr, var)
            return Result(text=f"d/d{var}: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if mode=="integrate":
            out = sp.integrate(expr, var)
            return Result(text=f"∫ {expr} d{var}: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if mode=="series":
            out = sp.series(expr, var, 0, 6)
            return Result(text=f"Series: {out}", data={"latex": sp.latex(out)})
        return Result(text="Unknown mode.")
