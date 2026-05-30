import time
import math

# 1. 절차적 프로그래밍 방식 (Procedural Approach)

def evaluate_brdf_procedural(NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo,
                              brdf_type="cook_torrance",
                              ndf_type="ggx", geom_type="smith",
                              fresnel_type="schlick"):
    """절차적 구현: BRDF 모델 및 내부 컴포넌트가 모두 분기문으로 처리됨."""

    # 최상위 BRDF 모델 분기
    if brdf_type == "cook_torrance":
        # NDF 분기
        if ndf_type == "ggx":
            alpha = roughness * roughness
            alpha2 = alpha * alpha
            denom = (NdotH * NdotH * (alpha2 - 1.0) + 1.0)
            D = alpha2 / (math.pi * denom * denom)
        elif ndf_type == "beckmann":
            alpha = roughness * roughness
            alpha2 = alpha * alpha
            cos2 = NdotH * NdotH
            if cos2 < 1e-5:
                D = 0.0
            else:
                tan2 = (1.0 - cos2) / cos2
                D = math.exp(-tan2 / alpha2) / (math.pi * alpha2 * cos2 * cos2)
        else:
            D = 1.0

        # Geometry 분기
        if geom_type == "smith":
            r = (roughness + 1.0)
            k = (r * r) / 8.0
            g1 = NdotV / (NdotV * (1.0 - k) + k)
            g2 = NdotL / (NdotL * (1.0 - k) + k)
            G = g1 * g2
        elif geom_type == "implicit":
            G = NdotV * NdotL
        else:
            G = 1.0

        # Fresnel 분기
        if fresnel_type == "schlick":
            F = f0 + (1.0 - f0) * math.pow(1.0 - VdotH, 5.0)
        else:
            F = f0

        denom = 4.0 * NdotV * NdotL
        if denom < 1e-5:
            return 0.0
        return (D * G * F) / denom

    elif brdf_type == "lambertian":
        return albedo / math.pi

    else:
        return 0.0


# 2. 객체지향 프로그래밍 방식 (Dual Strategy Pattern)

# --- 2.1 BRDF 모델 인터페이스 (1차 Strategy) ---
class IBRDF:
    def evaluate(self, NdotV: float, NdotL: float, NdotH: float, VdotH: float,
                 roughness: float, f0: float, albedo: float) -> float:
        raise NotImplementedError


# --- 2.2 Cook-Torrance 내부 컴포넌트 인터페이스 (2차 Strategy) ---
class IDistribution:
    def D(self, NdotH: float, roughness: float) -> float:
        raise NotImplementedError

class IGeometry:
    def G(self, NdotV: float, NdotL: float, roughness: float) -> float:
        raise NotImplementedError

class IFresnel:
    def F(self, VdotH: float, f0: float) -> float:
        raise NotImplementedError


# --- 2.3 Cook-Torrance 내부 컴포넌트 구현체 ---
class GGXDistribution(IDistribution):
    def D(self, NdotH, roughness):
        alpha = roughness * roughness
        alpha2 = alpha * alpha
        denom = (NdotH * NdotH * (alpha2 - 1.0) + 1.0)
        return alpha2 / (math.pi * denom * denom)

class BeckmannDistribution(IDistribution):
    def D(self, NdotH, roughness):
        alpha = roughness * roughness
        alpha2 = alpha * alpha
        cos2 = NdotH * NdotH
        if cos2 < 1e-5:
            return 0.0
        tan2 = (1.0 - cos2) / cos2
        return math.exp(-tan2 / alpha2) / (math.pi * alpha2 * cos2 * cos2)

class SmithGeometry(IGeometry):
    def G(self, NdotV, NdotL, roughness):
        r = (roughness + 1.0)
        k = (r * r) / 8.0
        g1 = NdotV / (NdotV * (1.0 - k) + k)
        g2 = NdotL / (NdotL * (1.0 - k) + k)
        return g1 * g2

class ImplicitGeometry(IGeometry):
    def G(self, NdotV, NdotL, roughness):
        return NdotV * NdotL

class SchlickFresnel(IFresnel):
    def F(self, VdotH, f0):
        return f0 + (1.0 - f0) * math.pow(1.0 - VdotH, 5.0)


# --- 2.4 BRDF 모델 구현체 ---
class CookTorranceBRDF(IBRDF):
    """Cook-Torrance 정반사 BRDF. 내부에 D, G, F 전략을 주입받음."""
    def __init__(self, ndf: IDistribution, geom: IGeometry, fresnel: IFresnel):
        self.ndf = ndf
        self.geom = geom
        self.fresnel = fresnel

    def evaluate(self, NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo):
        D = self.ndf.D(NdotH, roughness)
        G = self.geom.G(NdotV, NdotL, roughness)
        F = self.fresnel.F(VdotH, f0)
        denom = 4.0 * NdotV * NdotL
        if denom < 1e-5:
            return 0.0
        return (D * G * F) / denom

class LambertianBRDF(IBRDF):
    """Lambertian 난반사 BRDF. f_d = albedo / π"""
    def evaluate(self, NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo):
        return albedo / math.pi


# 3. 벤치마크

if __name__ == "__main__":
    ITERATIONS = 500_000
    print(f"=== PBR BRDF 벤치마크 (반복 {ITERATIONS:,}회) ===\n")

    NdotV, NdotL, NdotH, VdotH = 0.8, 0.7, 0.95, 0.85
    roughness, f0, albedo = 0.3, 0.04, 0.8

    # 1 절차적 (Cook-Torrance)
    start = time.perf_counter()
    s = 0.0
    for _ in range(ITERATIONS):
        s += evaluate_brdf_procedural(
            NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo,
            brdf_type="cook_torrance",
            ndf_type="ggx", geom_type="smith", fresnel_type="schlick"
        )
    proc_time = time.perf_counter() - start
    print(f"절차적 (Cook-Torrance): {proc_time:.5f}초")

    # 2 OOP (Cook-Torrance) ---
    ct_brdf = CookTorranceBRDF(GGXDistribution(), SmithGeometry(), SchlickFresnel())
    start = time.perf_counter()
    s = 0.0
    for _ in range(ITERATIONS):
        s += ct_brdf.evaluate(NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo)
    oop_time = time.perf_counter() - start
    print(f"OOP    (Cook-Torrance): {oop_time:.5f}초")

    overhead = (oop_time - proc_time) / proc_time * 100
    print(f"-> OOP 오버헤드: {overhead:+.2f}%\n")

    #  3) 다형성 시연 (BRDF 모델 교체
    print("--- 다형성 시연 (동일 인터페이스로 BRDF 모델 교체) ---")
    brdfs = [
        ("Cook-Torrance", ct_brdf),
        ("Lambertian",    LambertianBRDF()),
    ]
    for name, brdf in brdfs:
        val = brdf.evaluate(NdotV, NdotL, NdotH, VdotH, roughness, f0, albedo)
        print(f"  {name:<14}: {val:.5f}")