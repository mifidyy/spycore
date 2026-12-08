//! spydump — dump per-tick player state, game events and (POV demos) usercmds from a TF2 .dem to CSV/JSONL.
//! usage: spydump <demo.dem> <outdir> [--events-only] [--windows file] [--bin]
//! --bin: compact binary players.bin/usercmds.bin for the whole demo (see snapshot())
//! Outputs in <outdir>: meta.json, players.csv, events.jsonl, usercmds.csv
//! Only the Rust parser touches the (untrusted) demo bytes; Python reads the plain-text output.
use bitbuffer::BitRead;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use tf_demo_parser::demo::gameevent_gen::GameEvent;
use tf_demo_parser::demo::header::Header;
use tf_demo_parser::demo::packet::Packet;
use tf_demo_parser::demo::parser::{DemoHandler, RawPacketStream};
use tf_demo_parser::Demo;
mod pstate;

fn jstr(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: spydump <demo.dem> <outdir>");
        std::process::exit(2);
    }
    let events_only = args.iter().any(|a| a == "--events-only");
    let bin = args.iter().any(|a| a == "--bin");
    let mut windows: Vec<(u32, u32)> = Vec::new();
    if let Some(i) = args.iter().position(|a| a == "--windows") {
        if let Some(path) = args.get(i + 1) {
            for l in fs::read_to_string(path)?.lines() {
                let mut it = l.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                        windows.push((a, b));
                    }
                }
            }
        }
    }
    let in_win = |t: u32| -> bool { !events_only && (windows.is_empty() && !args.iter().any(|a| a == "--windows") || windows.iter().any(|(a, b)| t >= *a && t <= *b)) };
    let mut file = fs::read(&args[1])?;
    // header strings (server name, client nick, map, game dir: 4 x 260 bytes from offset 16) may contain non-UTF-8 bytes that the parser rejects; sanitise them in memory only
    for b in file.iter_mut().take(1056).skip(16) {
        if *b >= 0x80 {
            *b = b'?';
        }
    }
    let out = std::path::Path::new(&args[2]);
    fs::create_dir_all(out)?;
    let demo = Demo::new(&file);
    let analyser = pstate::SpyAnalyser::default();
    let extra = analyser.extra.clone();
    let mut handler = DemoHandler::with_analyser(analyser);
    let mut stream = demo.get_stream();
    let header = Header::read(&mut stream)?;
    handler.handle_header(&header);
    let mut packets = RawPacketStream::new(stream);

    let mut pw = BufWriter::new(File::create(out.join(if bin { "players.bin" } else { "players.csv" }))?);
    if !bin {
        writeln!(pw, "tick,entity,userid,team,class,x,y,z,yaw,pitch,health,state,ping,in_pvs,simtime")?;
    }
    let mut last_sim: Vec<u32> = vec![u32::MAX; 2048];
    let mut rw = BufWriter::new(File::create(out.join("roster.jsonl"))?);
    let mut seen: std::collections::HashMap<u32, (i32, String, String)> = std::collections::HashMap::new();
    let mut ew = BufWriter::new(File::create(out.join("events.jsonl"))?);
    let mut uw = BufWriter::new(File::create(out.join(if bin { "usercmds.bin" } else { "usercmds.csv" }))?);
    // pstate.bin: player conditions / active weapon / disguise / cloak, one 41-byte record per change (see pstate.rs)
    let mut sw = BufWriter::new(File::create(out.join("pstate.bin"))?);
    let mut last_rec: Vec<[u8; 41]> = vec![[0u8; 41]; pstate::MAXENT];
    let mut flush_pstate = |sw: &mut BufWriter<File>, tick: u32| -> std::io::Result<()> {
        let mut x = extra.borrow_mut();
        let mut d: Vec<usize> = x.dirty.drain().collect();
        d.sort_unstable();
        for i in d {
            let r = x.record(tick, i);
            // write only when the quantised record (everything but the tick) changed
            if r[4..] != last_rec[i][4..] {
                sw.write_all(&r)?;
                last_rec[i] = r;
            }
        }
        Ok(())
    };
    if !bin {
        writeln!(uw, "tick,seq,cmd,tick_count,pitch,yaw,roll,fwd,side,up,buttons")?;
    }

    let mut last_tick: Option<u32> = None;
    let mut ev_idx = 0usize;
    let mut n_packets = 0u64;
    let mut error: Option<String> = None;

    // binary record, little endian, 34 bytes:
    // tick u32, entity u16, userid i16, team u8, class u8, health i16, x f32, y f32, z f32,
    // yaw u16 (deg*65536/360 wrapped), pitch i16 (deg*100), state u8, ping u8, simtime u32
    // only rows with in_pvs && health>0 && simtime changed since the previous written row of that entity
    fn snapshot(
        pw: &mut BufWriter<File>,
        tick: u32,
        st: &tf_demo_parser::demo::data::game_state::GameState,
        bin: bool,
        last_sim: &mut Vec<u32>,
        rw: &mut BufWriter<File>,
        seen: &mut std::collections::HashMap<u32, (i32, String, String)>,
    ) -> std::io::Result<()> {
        for p in &st.players {
            // roster: log (tick, entity, uid, name, steam) whenever an entity's identity changes (names are only complete at demo end otherwise)
            if let Some(i) = p.info.as_ref() {
                let key = (u16::from(i.user_id) as i32, i.name.clone(), i.steam_id.clone());
                let ent = u32::from(p.entity);
                if seen.get(&ent) != Some(&key) {
                    writeln!(rw, "{{\"tick\":{},\"entity\":{},\"userid\":{},\"name\":{},\"steam_id\":{}}}", tick, ent, key.0, jstr(&key.1), jstr(&key.2))?;
                    seen.insert(ent, key);
                }
            }
            let team = p.team as u8;
            let class = p.class as u8;
            if team < 2 || class == 0 {
                continue;
            }
            let uid: i32 = p.info.as_ref().map(|i| u16::from(i.user_id) as i32).unwrap_or(-1);
            if bin {
                let ent = u32::from(p.entity) as usize;
                if !p.in_pvs || p.health <= 0 || ent >= last_sim.len() || last_sim[ent] == p.simulation_time as u32 {
                    continue;
                }
                last_sim[ent] = p.simulation_time as u32;
                let yaw = (((p.view_angle as f64).rem_euclid(360.0)) * 65536.0 / 360.0).round() as i64 as u16;
                pw.write_all(&tick.to_le_bytes())?;
                pw.write_all(&(ent as u16).to_le_bytes())?;
                pw.write_all(&(uid as i16).to_le_bytes())?;
                pw.write_all(&[team, class])?;
                pw.write_all(&(p.health as i16).to_le_bytes())?;
                pw.write_all(&p.position.x.to_le_bytes())?;
                pw.write_all(&p.position.y.to_le_bytes())?;
                pw.write_all(&p.position.z.to_le_bytes())?;
                pw.write_all(&yaw.to_le_bytes())?;
                pw.write_all(&((p.pitch_angle * 100.0).round() as i16).to_le_bytes())?;
                pw.write_all(&[p.state as u8, p.ping.min(255) as u8])?;
                pw.write_all(&(p.simulation_time as u32).to_le_bytes())?;
                continue;
            }
            writeln!(
                pw,
                "{},{},{},{},{},{:.2},{:.2},{:.2},{:.3},{:.3},{},{},{},{},{}",
                tick,
                u32::from(p.entity),
                uid,
                team,
                class,
                p.position.x,
                p.position.y,
                p.position.z,
                p.view_angle,
                p.pitch_angle,
                p.health,
                p.state as u8,
                p.ping,
                p.in_pvs as u8,
                p.simulation_time
            )?;
        }
        Ok(())
    }

    loop {
        let next = packets.next(&handler.state_handler);
        let packet = match next {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => {
                error = Some(format!("{e}"));
                break;
            }
        };
        n_packets += 1;
        let tick: u32 = u32::from(packet.tick());
        if let (Packet::UserCmd(u), true) = (&packet, in_win(tick)) {
            let c = &u.cmd;
            let f = |x: Option<f32>| x.unwrap_or(f32::NAN);
            if bin {
                // 40 bytes: tick u32, cmd i32, tick_count i32, pitch,yaw,roll f32, fwd,side,up f32, buttons u32 = 4+4+4+12+12+4 = 40
                uw.write_all(&tick.to_le_bytes())?;
                uw.write_all(&(c.command_number.map(|v| v as i32).unwrap_or(-1)).to_le_bytes())?;
                uw.write_all(&(c.tick_count.map(|v| v as i32).unwrap_or(-1)).to_le_bytes())?;
                for k in 0..3 {
                    uw.write_all(&f(c.view_angles[k]).to_le_bytes())?;
                }
                for k in 0..3 {
                    uw.write_all(&f(c.movement[k]).to_le_bytes())?;
                }
                uw.write_all(&(c.buttons.map(|v| v as u32).unwrap_or(u32::MAX)).to_le_bytes())?;
            } else {
            writeln!(
                uw,
                "{},{},{},{},{},{},{},{},{},{},{}",
                tick,
                u.sequence_out,
                c.command_number.map(|v| v as i64).unwrap_or(-1),
                c.tick_count.map(|v| v as i64).unwrap_or(-1),
                f(c.view_angles[0]),
                f(c.view_angles[1]),
                f(c.view_angles[2]),
                f(c.movement[0]),
                f(c.movement[1]),
                f(c.movement[2]),
                c.buttons.map(|v| v as i64).unwrap_or(-1)
            )?;
            }
        }
        if let Some(lt) = last_tick {
            if tick != lt {
                flush_pstate(&mut sw, lt)?;
            }
            if tick != lt && in_win(lt) {
                snapshot(&mut pw, lt, handler.borrow_output(), bin, &mut last_sim, &mut rw, &mut seen)?;
            }
        }
        last_tick = Some(tick);
        if let Err(e) = handler.handle_packet(packet) {
            error = Some(format!("{e}"));
            break;
        }
        let st = handler.borrow_output();
        while ev_idx < st.events.len() {
            let (t, ev) = &st.events[ev_idx];
            let t: u32 = u32::from(*t);
            match ev {
                GameEvent::PlayerDeath(d) => {
                    writeln!(
                        ew,
                        "{{\"type\":\"death\",\"tick\":{},\"victim_uid\":{},\"attacker_uid\":{},\"assister_uid\":{},\"weapon\":{},\"weapon_id\":{},\"custom_kill\":{},\"damage_bits\":{},\"crit\":{},\"silent\":{},\"death_flags\":{}}}",
                        t, d.user_id, d.attacker, d.assister, jstr(&d.weapon.to_string()), d.weapon_id, d.custom_kill, d.damage_bits, d.crit_type, d.silent_kill, d.death_flags
                    )?;
                }
                GameEvent::PlayerHurt(h) => {
                    writeln!(
                        ew,
                        "{{\"type\":\"hurt\",\"tick\":{},\"victim_uid\":{},\"attacker_uid\":{},\"damage\":{},\"health\":{},\"custom\":{},\"weapon_id\":{},\"crit\":{}}}",
                        t, h.user_id, h.attacker, h.damage_amount, h.health, h.custom, h.weapon_id, h.crit
                    )?;
                }
                GameEvent::PlayerSpawn(s) => {
                    writeln!(ew, "{{\"type\":\"spawn\",\"tick\":{},\"uid\":{},\"team\":{},\"class\":{}}}", t, s.user_id, s.team, s.class)?;
                }
                GameEvent::PlayerChangeClass(c) => {
                    writeln!(ew, "{{\"type\":\"changeclass\",\"tick\":{},\"uid\":{},\"class\":{}}}", t, c.user_id, c.class)?;
                }
                _ => {}
            }
            ev_idx += 1;
        }
    }
    let st = handler.borrow_output();
    if let Some(lt) = last_tick {
        if in_win(lt) {
            snapshot(&mut pw, lt, st, bin, &mut last_sim, &mut rw, &mut seen)?;
        }
    }
    if let Some(lt) = last_tick {
        flush_pstate(&mut sw, lt)?;
    }
    sw.flush()?;
    // server class names, so pstate.bin's weapon_class ids can be read
    let names: Vec<String> = extra.borrow().class_names.iter().map(|n| jstr(n)).collect();
    fs::write(out.join("classes.json"), format!("[{}]", names.join(",")))?;
    pw.flush()?;
    ew.flush()?;
    uw.flush()?;
    rw.flush()?;

    // meta + player table (names/steam ids stay local; anonymise before sharing anything)
    let mut players = String::new();
    for p in &st.players {
        if let Some(i) = &p.info {
            if !players.is_empty() {
                players.push(',');
            }
            players.push_str(&format!(
                "{{\"entity\":{},\"userid\":{},\"name\":{},\"steam_id\":{},\"is_hltv\":{},\"team\":{},\"class\":{}}}",
                u32::from(p.entity),
                u16::from(i.user_id),
                jstr(&i.name),
                jstr(&i.steam_id),
                0,
                p.team as u8,
                p.class as u8
            ));
        }
    }
    let meta = format!(
        "{{\"file\":{},\"demo_type\":{},\"protocol\":{},\"server\":{},\"nick\":{},\"map\":{},\"duration\":{},\"header_ticks\":{},\"interval_per_tick\":{},\"packets\":{},\"incomplete\":{},\"error\":{},\"last_tick\":{},\"players\":[{}]}}",
        jstr(&args[1]),
        jstr(&header.demo_type),
        header.protocol,
        jstr(&header.server),
        jstr(&header.nick),
        jstr(&header.map),
        header.duration,
        header.ticks,
        st.interval_per_tick,
        n_packets,
        packets.incomplete,
        error.as_ref().map(|e| jstr(e)).unwrap_or("null".into()),
        last_tick.map(|t| t as i64).unwrap_or(-1),
        players
    );
    fs::write(out.join("meta.json"), meta)?;
    Ok(())
}
