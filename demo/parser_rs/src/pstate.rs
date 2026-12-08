//! Extra per-player state the crate's GameStateAnalyser does not expose:
//! player conditions (cloak, disguise, Dead Ringer feign, shield charge ...), the active weapon
//! (server class + item definition index), disguise team/class, cloak meter, feign-death-ready,
//! the knife's m_bReadyToBackstab and the demoman charge meter.
//! Wraps GameStateAnalyser so the existing output (players.bin etc.) is unchanged.
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::convert::TryFrom;
use tf_demo_parser::demo::data::game_state::GameState;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::packetentities::PacketEntity;
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::packet::datatable::{ParseSendTable, ServerClass};
use tf_demo_parser::demo::packet::message::MessagePacketMeta;
use tf_demo_parser::demo::packet::stringtable::StringTableEntry;
use tf_demo_parser::demo::parser::gamestateanalyser::GameStateAnalyser;
use tf_demo_parser::demo::parser::handler::BorrowMessageHandler;
use tf_demo_parser::demo::parser::MessageHandler;
use tf_demo_parser::demo::sendprop::{SendPropIdentifier, SendPropValue};
use tf_demo_parser::{MessageType, ParserState};

pub const MAXENT: usize = 2048;

#[derive(Clone, Copy, Default, PartialEq)]
pub struct PState {
    pub cond: [u32; 5],
    pub active: u32, // m_hActiveWeapon handle (low 11 bits = entity index)
    pub disguise_team: u8,
    pub disguise_class: u8,
    pub cloak: f32,
    pub feign_ready: bool,
    pub shield: bool,
    pub charge: f32,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub struct WState {
    pub class: u16, // server class id
    pub def: u32,   // item definition index
    pub ready_backstab: bool,
}

pub struct Extra {
    pub class_names: Vec<String>,
    pub players: Vec<PState>,
    pub weapons: Vec<WState>,
    pub is_player: Vec<bool>,
    pub dirty: HashSet<usize>,
}

impl Default for Extra {
    fn default() -> Self {
        Extra {
            class_names: Vec::new(),
            players: vec![PState::default(); MAXENT],
            weapons: vec![WState::default(); MAXENT],
            is_player: vec![false; MAXENT],
            dirty: HashSet::new(),
        }
    }
}

fn int(v: &SendPropValue) -> i64 {
    i64::try_from(v).unwrap_or_default()
}
fn flt(v: &SendPropValue) -> f32 {
    f32::try_from(v).unwrap_or_else(|_| int(v) as f32)
}

const COND: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nPlayerCond");
const COND_BITS: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerConditionListExclusive", "_condition_bits");
const COND1: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nPlayerCondEx");
const COND2: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nPlayerCondEx2");
const COND3: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nPlayerCondEx3");
const COND4: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nPlayerCondEx4");
const ACTIVE: SendPropIdentifier = SendPropIdentifier::new("DT_BaseCombatCharacter", "m_hActiveWeapon");
const DTEAM: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nDisguiseTeam");
const DCLASS: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_nDisguiseClass");
const CLOAK: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_flCloakMeter");
const FEIGN: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_bFeignDeathReady");
const SHIELD: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_bShieldEquipped");
const CHARGE: SendPropIdentifier = SendPropIdentifier::new("DT_TFPlayerShared", "m_flChargeMeter");
const ITEMDEF: SendPropIdentifier = SendPropIdentifier::new("DT_ScriptCreatedItem", "m_iItemDefinitionIndex");
const BACKSTAB: SendPropIdentifier = SendPropIdentifier::new("DT_TFWeaponKnife", "m_bReadyToBackstab");

impl Extra {
    fn entity(&mut self, e: &PacketEntity, ps: &ParserState) {
        let idx = u32::from(e.entity_index) as usize;
        if idx >= MAXENT {
            return;
        }
        let cid = usize::from(e.server_class);
        let name = self.class_names.get(cid).map(|s| s.as_str()).unwrap_or("");
        if name == "CTFPlayer" {
            self.is_player[idx] = true;
            let before = self.players[idx];
            let p = &mut self.players[idx];
            for prop in e.props(ps) {
                let v = &prop.value;
                match prop.identifier {
                    COND | COND_BITS => p.cond[0] = int(v) as u32,
                    COND1 => p.cond[1] = int(v) as u32,
                    COND2 => p.cond[2] = int(v) as u32,
                    COND3 => p.cond[3] = int(v) as u32,
                    COND4 => p.cond[4] = int(v) as u32,
                    ACTIVE => p.active = int(v) as u32,
                    DTEAM => p.disguise_team = int(v) as u8,
                    DCLASS => p.disguise_class = int(v) as u8,
                    CLOAK => p.cloak = flt(v),
                    FEIGN => p.feign_ready = int(v) != 0,
                    SHIELD => p.shield = int(v) != 0,
                    CHARGE => p.charge = flt(v),
                    _ => {}
                }
            }
            if *p != before {
                self.dirty.insert(idx);
            }
        } else if name.starts_with("CTF") || name.starts_with("CWeapon") {
            // weapons and wearables: remember class + item def; mark owners dirty when something changes
            let before = self.weapons[idx];
            let w = &mut self.weapons[idx];
            if w.class != cid as u16 {
                *w = WState { class: cid as u16, ..Default::default() };
            }
            for prop in e.props(ps) {
                match prop.identifier {
                    ITEMDEF => w.def = int(&prop.value) as u32,
                    BACKSTAB => w.ready_backstab = int(&prop.value) != 0,
                    _ => {}
                }
            }
            if *w != before {
                for (pi, p) in self.players.iter().enumerate() {
                    if self.is_player[pi] && (p.active & 0x7FF) as usize == idx {
                        self.dirty.insert(pi);
                    }
                }
            }
        }
    }

    /// 41-byte record for player `idx`:
    /// tick u32, entity u16, cond[5] u32, weapon_class u16, weapon_def u32,
    /// disguise_team u8, disguise_class u8, cloak u8 (0..100), charge u8 (0..100), flags u8
    /// flags: 1 feign_ready, 2 ready_to_backstab (active knife), 4 shield equipped, 8 active weapon known
    pub fn record(&self, tick: u32, idx: usize) -> [u8; 41] {
        let p = &self.players[idx];
        let mut r = [0u8; 41];
        r[0..4].copy_from_slice(&tick.to_le_bytes());
        r[4..6].copy_from_slice(&(idx as u16).to_le_bytes());
        for k in 0..5 {
            r[6 + 4 * k..10 + 4 * k].copy_from_slice(&p.cond[k].to_le_bytes());
        }
        let wi = (p.active & 0x7FF) as usize;
        let known = p.active != 0 && p.active != 0x1FFFFF && wi < MAXENT && wi != 0 && !self.is_player[wi];
        let w = if known { self.weapons[wi] } else { WState { class: u16::MAX, def: u32::MAX, ready_backstab: false } };
        r[26..28].copy_from_slice(&w.class.to_le_bytes());
        r[28..32].copy_from_slice(&w.def.to_le_bytes());
        r[32] = p.disguise_team;
        r[33] = p.disguise_class;
        r[34] = p.cloak.clamp(0.0, 100.0).round() as u8;
        r[35] = p.charge.clamp(0.0, 100.0).round() as u8;
        r[36] = (p.feign_ready as u8) | ((w.ready_backstab as u8) << 1) | ((p.shield as u8) << 2) | ((known as u8) << 3);
        // bytes 37..41: reserved (active weapon handle low bits, for debugging)
        r[37..41].copy_from_slice(&p.active.to_le_bytes());
        r
    }
}

#[derive(Default)]
pub struct SpyAnalyser {
    pub inner: GameStateAnalyser,
    pub extra: Rc<RefCell<Extra>>,
}

impl MessageHandler for SpyAnalyser {
    type Output = GameState;
    fn does_handle(t: MessageType) -> bool {
        GameStateAnalyser::does_handle(t)
    }
    fn handle_message(&mut self, message: &Message, tick: DemoTick, ps: &ParserState) {
        if let Message::PacketEntities(m) = message {
            let mut x = self.extra.borrow_mut();
            for e in &m.entities {
                x.entity(e, ps);
            }
            for id in &m.removed_entities {
                let i = u32::from(*id) as usize;
                if i < MAXENT {
                    x.weapons[i] = WState::default();
                }
            }
        }
        self.inner.handle_message(message, tick, ps);
    }
    fn handle_string_entry(&mut self, table: &str, index: usize, entry: &StringTableEntry, ps: &ParserState) {
        self.inner.handle_string_entry(table, index, entry, ps);
    }
    fn handle_data_tables(&mut self, tables: &[ParseSendTable], classes: &[ServerClass], ps: &ParserState) {
        self.extra.borrow_mut().class_names = classes.iter().map(|c| c.name.to_string()).collect();
        self.inner.handle_data_tables(tables, classes, ps);
    }
    fn handle_packet_meta(&mut self, tick: DemoTick, meta: &MessagePacketMeta, ps: &ParserState) {
        self.inner.handle_packet_meta(tick, meta, ps);
    }
    fn into_output(self, ps: &ParserState) -> GameState {
        self.inner.into_output(ps)
    }
}

impl BorrowMessageHandler for SpyAnalyser {
    fn borrow_output(&self, ps: &ParserState) -> &GameState {
        self.inner.borrow_output(ps)
    }
}
