use nlo_core::bvh_mesh::{generate_game_scene, EnvSkyFog, GameMeshScene, GameSceneFamily, MeshBuilder, TriMaterial};
use nlo_core::mc_3d::McCamera3D;
use nlo_cuda::cuda_game_gi::{CudaBvhScene, CudaGameGiKernels, CudaGameGiWorkspace, GameGiConfig};
use nlo_cuda::cuda_mc::CudaMcNrcKernels;
use nlo_cuda::CudaEngine;

fn mse(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum::<f64>()
        / (a.len().max(1) as f64)
}

#[test]
fn test_game_gi_zero_indirect_and_hybrid_beat_controls_at_hd() {
    let eng = match CudaEngine::new(0) {
        Ok(e) => e,
        Err(_) => return,
    };
    let k_gi = CudaGameGiKernels::new(&eng).unwrap();
    let k_mc = CudaMcNrcKernels::new(&eng).unwrap();

    let (w, h) = (640usize, 360usize);
    let mut ws = CudaGameGiWorkspace::new(&eng, 2048, 1280, 720, 42).unwrap();
    let cfg_zero = GameGiConfig { gi_mode: 0, train_steps: 3, ..GameGiConfig::default() };
    let cfg_hyb = GameGiConfig { gi_mode: 1, train_steps: 3, ..GameGiConfig::default() };
    let cfg_blind = GameGiConfig { blind_zero: true, ..cfg_zero };
    let cfg_nonrc = GameGiConfig { use_nrc: false, train_steps: 0, ..cfg_zero };

    for fam in [GameSceneFamily::ArchVilla, GameSceneFamily::Colonnade, GameSceneFamily::NeonCorridor] {
        let sc = generate_game_scene(9500, fam);
        let (cu_sc, _) = CudaBvhScene::from_scene(&eng, &sc).unwrap();
        let base_cam = McCamera3D {
            pos: sc.default_cam_pos,
            look_at: sc.default_cam_look,
            up: [0.0, 1.0, 0.0],
            fov_deg: sc.default_fov_deg,
        };
        let dx = if matches!(fam, GameSceneFamily::ArchVilla) { 0.16 } else { 0.12 };
        let cam_fin = McCamera3D { pos: [base_cam.pos[0] + dx, base_cam.pos[1], base_cam.pos[2] + 0.08], ..base_cam };
        let (ref_hdr, _) = ws.render_pure_mc(&eng, &k_gi, &cu_sc, &cam_fin, w, h, 160, 10, 9999).unwrap();
        let (mc1, mc1_ms) = ws.render_pure_mc(&eng, &k_gi, &cu_sc, &cam_fin, w, h, 1, 10, 777).unwrap();

        let mut run_seq = |cfg: GameGiConfig| {
            ws.reset_all(&eng, 101, -4.0).unwrap();
            let mut last = None;
            for f in 0..16 {
                let frac = (f as f32) / 15.0;
                let cf = McCamera3D {
                    pos: [base_cam.pos[0] + dx * frac, base_cam.pos[1], base_cam.pos[2] + 0.08 * frac],
                    ..base_cam
                };
                last = Some(ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cf, w, h, &cfg, 5000 + f as u64).unwrap());
            }
            last.unwrap()
        };

        let r_z = run_seq(cfg_zero);
        let r_h = run_seq(cfg_hyb);
        let r_b = run_seq(cfg_blind);
        let r_n = run_seq(cfg_nonrc);

        let mz = mse(&r_z.hdr, &ref_hdr);
        let mh = mse(&r_h.hdr, &ref_hdr);
        let mb = mse(&r_b.hdr, &ref_hdr);
        let mn = mse(&r_n.hdr, &ref_hdr);
        let mm = mse(&mc1, &ref_hdr);

        println!(
            "[{fam:?} 640x360] ZeroInd={mz:.5} ({:.2}ms) | Hyb1B={mh:.5} ({:.2}ms) | Blind={mb:.5} | NoNRC={mn:.5} | PureMC1={mm:.5} ({mc1_ms:.2}ms)",
            r_z.total_ms, r_h.total_ms
        );

        assert!(mz < mb, "{fam:?}: Zero-Indirect Hash-NRC must clear Blind Zero ({mz} vs {mb})");
        assert!(mz < mn, "{fam:?}: Zero-Indirect Hash-NRC must beat direct-only GI ({mz} vs {mn})");
        assert!(mh < mb, "{fam:?}: Hybrid 1-Bounce Hash-NRC must clear Blind Zero ({mh} vs {mb})");
        assert!(mz < mm && mh < mm, "{fam:?}: GameGI must beat Pure 1-spp MC ({mz}/{mh} vs {mm})");
    }

    // Warmed 8-frame 1280x720 (720p) benchmark breakdown (profile_stages=true + profile_stages=false async throughput)
    let sc = generate_game_scene(9500, GameSceneFamily::ArchVilla);
    let (cu_sc, _) = CudaBvhScene::from_scene(&eng, &sc).unwrap();
    let cam_fin = McCamera3D {
        pos: [sc.default_cam_pos[0] + 0.16, sc.default_cam_pos[1], sc.default_cam_pos[2] + 0.08],
        look_at: sc.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: sc.default_fov_deg,
    };
    ws.reset_all(&eng, 101, -4.0).unwrap();
    let cfg_hd = GameGiConfig { train_steps: 2, ..cfg_zero };
    let _ = ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_fin, 1280, 720, &cfg_hd, 880).unwrap();
    let (mut tg, mut tr, mut tt, mut te, mut ts, mut ttot) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for f in 0..8 {
        let r = ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_fin, 1280, 720, &cfg_hd, 881 + f).unwrap();
        tg += r.gbuf_ms / 8.0;
        tr += r.restir_ms / 8.0;
        tt += r.nrc_train_ms / 8.0;
        te += r.nrc_eval_ms / 8.0;
        ts += r.svgf_ms / 8.0;
        ttot += r.total_ms / 8.0;
    }
    let cfg_fast = GameGiConfig { profile_stages: false, ..cfg_hd };
    let mut tfast = 0.0;
    for f in 0..8 {
        tfast += ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_fin, 1280, 720, &cfg_fast, 900 + f).unwrap().total_ms / 8.0;
    }
    println!(
        "[720p 1280x720 warmed 8-frame avg] profiled={ttot:.2}ms (gbuf={tg:.2}, restir={tr:.2}, train={tt:.2}, eval={te:.2}, svgf={ts:.2}) | async={tfast:.2}ms ({:.1} FPS)",
        1000.0 / tfast.max(0.1)
    );
}

#[test]
fn test_thin_wall_light_leaking_prevention() {
    // 6cm thin wall separating bright Room A (emitter inside [-3..-0.03]) and sealed dark Room B (+0.03 < x < 3.0, zero lights!)
    let eng = match CudaEngine::new(0) {
        Ok(e) => e,
        Err(_) => return,
    };
    let k_gi = CudaGameGiKernels::new(&eng).unwrap();
    let k_mc = CudaMcNrcKernels::new(&eng).unwrap();

    let mut b = MeshBuilder::new();
    let white = b.add_mat(TriMaterial::diffuse([0.75, 0.75, 0.75]));
    let bright = b.add_mat(TriMaterial::emissive([28.0, 22.0, 14.0]));
    b.add_box([0.0, -0.1, 0.0], [3.2, 0.1, 3.2], 0.0, white);
    b.add_box([0.0, 3.1, 0.0], [3.2, 0.1, 3.2], 0.0, white);
    b.add_box([-3.1, 1.5, 0.0], [0.1, 1.6, 3.2], 0.0, white);
    b.add_box([3.1, 1.5, 0.0], [0.1, 1.6, 3.2], 0.0, white);
    b.add_box([0.0, 1.5, 3.1], [3.2, 1.6, 0.1], 0.0, white);
    b.add_box([0.0, 1.5, -3.1], [3.2, 1.6, 0.1], 0.0, white);
    b.add_box([0.0, 1.5, 0.0], [0.03, 1.6, 3.2], 0.0, white); // 6cm partition wall at x = 0
    b.add_box([-1.5, 2.95, 0.5], [0.8, 0.04, 0.8], 0.0, bright); // Light ONLY in Room A (x < 0)

    let sc = GameMeshScene {
        tris: b.tris,
        materials: b.materials,
        env: EnvSkyFog::default(),
        default_cam_pos: [1.5, 1.5, -2.5],
        default_cam_look: [0.0, 1.4, 0.5],
        default_fov_deg: 65.0,
    };
    let (cu_sc, _) = CudaBvhScene::from_scene(&eng, &sc).unwrap();
    let mut ws = CudaGameGiWorkspace::new(&eng, 2048, 320, 240, 77).unwrap();

    let cam_a = McCamera3D { pos: [-1.5, 1.5, -2.5], look_at: [0.0, 1.4, 0.5], up: [0.0, 1.0, 0.0], fov_deg: 65.0 };
    ws.step_online_train(&eng, &k_gi, &k_mc, &cu_sc, &cam_a, 320.0 / 240.0, 24, 2048, 0.015, 0.90, 100, false, 5).unwrap();

    // Direct ReSTIR + BVH must have strictly zero leak into sealed Room B
    ws.reset_history();
    let cam_b = McCamera3D { pos: sc.default_cam_pos, look_at: sc.default_cam_look, up: [0.0, 1.0, 0.0], fov_deg: 65.0 };
    let nonrc_b = ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_b, 320, 240, &GameGiConfig { use_nrc: false, train_steps: 0, ..GameGiConfig::default() }, 300).unwrap().hdr;
    let max_nonrc = nonrc_b.iter().copied().fold(0.0f32, f32::max);
    assert!(max_nonrc < 1e-6, "Direct ReSTIR leaked through 6cm solid wall: max={max_nonrc}");

    // Alternating A/B training across 6cm wall must preserve dark Room B separation via normal-biased Hash-NRC
    ws.reset_all(&eng, 77, -4.0).unwrap();
    for step_pair in 0..28 {
        ws.step_online_train(&eng, &k_gi, &k_mc, &cu_sc, &cam_a, 320.0 / 240.0, 1, 1024, 0.016, 0.90, 100 + step_pair, false, 5).unwrap();
        ws.step_online_train(&eng, &k_gi, &k_mc, &cu_sc, &cam_b, 320.0 / 240.0, 1, 1024, 0.016, 0.90, 500 + step_pair, false, 5).unwrap();
    }
    ws.reset_history();
    let cfg_b = GameGiConfig { gi_mode: 0, train_steps: 0, ..GameGiConfig::default() };
    let hdr_b = ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_b, 320, 240, &cfg_b, 800).unwrap().hdr;
    let mean_b: f32 = hdr_b.iter().sum::<f32>() / (hdr_b.len() as f32);
    ws.reset_history();
    let hdr_a = ws.render_frame(&eng, &k_gi, &k_mc, &cu_sc, &cam_a, 320, 240, &cfg_b, 900).unwrap().hdr;
    let mean_a: f32 = hdr_a.iter().sum::<f32>() / (hdr_a.len() as f32);
    println!("[6cm Thin-Wall Two-Sided Separation] NoNRC_B={max_nonrc:.6} | Room_A_mean={mean_a:.3} | Room_B_mean={mean_b:.4}");
    assert!(mean_a > 1.0 && mean_b < 0.08, "Thin wall failed separation: A={mean_a}, B={mean_b}");
}
