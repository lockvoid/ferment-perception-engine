//! Select the test adapter once by DXGI name, keeping the exact LUID.
use ferment_engine_media::AdapterLuid;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};

pub(super) fn selected() -> (IDXGIAdapter1, AdapterLuid) {
    let requested = std::env::var("FERMENT_GATE_ADAPTER").expect("select a DXGI adapter");
    assert!(!requested.is_empty());
    // SAFETY: DXGI owns the adapter list. Each returned COM reference is retained.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().unwrap();
        let (card, luid) = (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .find_map(|card| {
                let desc = card.GetDesc1().unwrap();
                let name = String::from_utf16_lossy(&desc.Description);
                name.contains(&requested)
                    .then_some((card, desc.AdapterLuid))
            })
            .unwrap_or_else(|| panic!("missing adapter {requested}"));
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
        bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
        println!("{requested} LUID {bytes:x?}");
        (card, AdapterLuid(bytes))
    }
}
