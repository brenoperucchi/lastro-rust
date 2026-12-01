//! R3: `layer_table` + `portable_gather` reproduzem `escreve_tabela` para qualquer top-8; o PTX do `gather_addrs` tem a forma esperada.
use moe_rt::experts_grade::{escreve_tabela, N_EXPERTS_GRADE};
use moe_rt::moe_gpu::DimsMoe;
use moe_rt::resident::{layer_table, portable_gather, GATHER_PTX};

const NE: usize = 128;
const LAYERS: usize = 3;

fn layout() -> moe_rt::q8_gpu::LayoutExpert {
    DimsMoe { n_embd: 2048, n_expert: NE, n_usados: 8, n_ff_exp: 512, n_ff_shexp: 512 }.layout()
}

fn addresses() -> Vec<u64> {
    let b = layout().bytes_expert().unwrap() as u64;
    // experts de cada camada em sequência, a partir de uma base par; a ordem não é a do índice (permutação fixa) para pegar troca de índice
    (0..LAYERS * NE).map(|i| 0x7000_0000_0000u64 + ((i * 37) % (LAYERS * NE)) as u64 * b).collect()
}

#[test]
fn r3_gather_equals_escreve_tabela_for_every_layer_and_random_top8() {
    let addr = addresses();
    let lay = layout();
    let mut st = 0x1234_5678u64;
    for layer in 0..LAYERS {
        let table = layer_table(&addr, layer, NE, lay).unwrap();
        assert_eq!(table.len(), 3 * NE);
        for _ in 0..500 {
            let mut ids: Vec<u32> = Vec::new();
            while ids.len() < N_EXPERTS_GRADE {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let id = ((st >> 33) % NE as u64) as u32;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            let (got, bad) = portable_gather(&table, &ids, NE);
            assert!(!bad);
            let fatias: Vec<u64> = ids.iter().map(|&e| addr[layer * NE + e as usize]).collect();
            let mut want = [0i64; 3 * N_EXPERTS_GRADE];
            escreve_tabela(&mut want, &fatias, lay).unwrap();
            assert_eq!(got, want, "camada {layer} ids {ids:?}");
        }
    }
}

#[test]
fn r3_gather_marks_bad_and_never_writes_address_zero() {
    let addr = addresses();
    let table = layer_table(&addr, 1, NE, layout()).unwrap();
    let ids = [3u32, NE as u32, 5, 6, 7, 8, 9, u32::MAX];
    let (got, bad) = portable_gather(&table, &ids, NE);
    assert!(bad);
    assert!(got.iter().all(|&a| a != 0));
    assert_eq!(got[1], table[0], "id inválido usa o id 0 (gate)");
    assert_eq!(got[2 * N_EXPERTS_GRADE + 7], table[2 * NE], "id inválido usa o id 0 (down)");
}

#[test]
fn r3_layer_table_refuses_bad_input() {
    let addr = addresses();
    let lay = layout();
    assert!(layer_table(&addr, LAYERS, NE, lay).is_err(), "camada fora");
    assert!(layer_table(&addr, 0, 0, lay).is_err(), "zero experts");
    assert!(layer_table(&addr[..NE + 1], 0, NE, lay).is_err(), "tamanho não múltiplo");
    let mut z = addr.clone();
    z[5] = 0;
    assert!(layer_table(&z, 0, NE, lay).is_err(), "endereço zero");
    let mut o = addr.clone();
    o[NE + 2] += 1;
    assert!(layer_table(&o, 1, NE, lay).is_err(), "endereço ímpar");
    assert!(layer_table(&o, 0, NE, lay).is_ok(), "a camada 0 não tem o endereço ímpar");
}

#[test]
fn r3_gather_ptx_has_the_expected_shape() {
    for s in [".visible .entry gather_addrs(", ".param .u64 p_table", ".param .u64 p_ids", ".param .u32 p_n", ".param .u64 p_out", ".param .u64 p_bad", "setp.ge.u32 %p1, %r2, 24;", "@%p2 mov.u32 %r5, 0;", "st.global.u64 [%rd11], %rd9;"] {
        assert!(GATHER_PTX.contains(s), "falta no PTX: {s}");
    }
}
