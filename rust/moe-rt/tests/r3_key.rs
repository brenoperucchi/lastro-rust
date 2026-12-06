//! R3: a chave `LASTRO_R3` e a forma do caminho residente (uma espera, sem lote do cache), sem GPU.
use moe_rt::resident::{key_from_text, parse_key, ResidentKey};

#[test]
fn r3_key_parses_off_on_and_refuses_anything_else() {
    assert_eq!(key_from_text(None).unwrap(), ResidentKey::Off);
    assert_eq!(parse_key("off").unwrap(), ResidentKey::Off);
    assert_eq!(parse_key("on").unwrap(), ResidentKey::On);
    for t in ["", "On", "ON", "1", "true", " on", "on "] {
        assert!(parse_key(t).is_err(), "{t:?}");
    }
}

#[test]
fn r3_resident_path_waits_once_and_never_asks_the_cache() {
    let src = include_str!("../src/moe_gpu.rs");
    let ini = src.find("fn passo_resident(").expect("passo_resident");
    let fim = ini + src[ini..].find("\n    }\n").expect("fim de passo_resident");
    let body = &src[ini..fim];
    assert_eq!(body.matches("baixa_f32_u32(").count(), 1, "uma descida só");
    for proibido in ["baixa(", "baixa_varias(", "com_lote(", ".pedir(", "synchronize(", "sync_op(", "Lanc::Sync", "decide(", "roteia"] {
        assert!(!body.contains(proibido), "passo_resident não pode conter {proibido}");
    }
    let ordem = ["enfileira_em(", "moe_router(", "route.launch(", "gather.launch(", "lanca_experts_to_down(", "self.shared(", "baixa_f32_u32(", "pend.esperou()", "bad_r[0] != 0", "bad_g[0] != 0"];
    let pos: Vec<usize> = ordem.iter().map(|t| body.find(t).unwrap_or_else(|| panic!("falta {t}"))).collect();
    assert!(pos.windows(2).all(|w| w[0] < w[1]), "ordem errada: {ordem:?} em {pos:?}");
}

#[test]
fn r3_key_is_checked_before_the_old_path_in_passo_l() {
    let src = include_str!("../src/moe_gpu.rs");
    let ini = src.find("pub fn passo_l(").expect("passo_l");
    let fim = ini + src[ini..].find("\n    }\n").expect("fim de passo_l");
    let body = &src[ini..fim];
    let k = body.find("crate::resident::key()").expect("chave lida em passo_l");
    let a = body.find("lanc != Lanc::Async").expect("exige encadeado");
    let r = body.find("self.passo_resident(").expect("desvia para o R3");
    let old = body.find("self.roteia_l(").expect("caminho antigo");
    assert!(k < a && a < r && r < old);
}
