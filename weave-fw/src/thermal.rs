
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThrottleAction {
    None,
    ReduceClock,
    ReduceVoltage,
    PowerGate,
    EmergencyShutdown,
}

#[derive(Debug, Clone, Copy)]
pub struct ThermalTrip {
    pub warm: f32,
    pub hot: f32,
    pub critical: f32,
}

impl Default for ThermalTrip {
    fn default() -> Self {
        Self {
            warm: 75.0,
            hot: 90.0,
            critical: 105.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ThermalZone {
    pub zone_id: u8,
    pub temp_c: f32,
    pub fan_pwm: u8,
}

#[derive(Debug, Clone)]
pub struct ThermalManager {
    pub zones: Vec<ThermalZone>,
    pub ambient_c: f32,
    pub global_pwm: u8,
    pub throttling_active: bool,
    pub trip: ThermalTrip,
}

impl ThermalManager {
    pub fn new(num_zones: u32) -> Self {
        let mut zones = Vec::with_capacity(num_zones as usize);
        for i in 0..num_zones {
            zones.push(ThermalZone {
                zone_id: i as u8,
                temp_c: 25.0,
                fan_pwm: 76,
            });
        }
        Self {
            zones,
            ambient_c: 25.0,
            global_pwm: 76,
            throttling_active: false,
            trip: ThermalTrip::default(),
        }
    }

    pub fn read_temp(&self, zone_id: u32) -> f32 {
        if (zone_id as usize) < self.zones.len() {
            self.zones[zone_id as usize].temp_c
        } else {
            self.ambient_c
        }
    }

    pub fn update_temps(&mut self, power_w: f64) {
        let cooling = (self.global_pwm as f64 / 255.0) * 0.5;
        let dt = (power_w * 0.1 - cooling) as f32;
        for zone in &mut self.zones {
            zone.temp_c += dt;
            if zone.temp_c < self.ambient_c {
                zone.temp_c = self.ambient_c;
            }
        }
    }

    pub fn manage_fans(&mut self) -> u8 {
        let mut max_temp = self.ambient_c;
        for zone in &self.zones {
            if zone.temp_c > max_temp {
                max_temp = zone.temp_c;
            }
        }
        let pwm = if max_temp < 60.0 {
            76
        } else if max_temp < 75.0 {
            let t = (max_temp - 60.0) / 15.0;
            (76.0 + t * (178.0 - 76.0)) as u8
        } else if max_temp < 90.0 {
            let t = (max_temp - 75.0) / 15.0;
            (178.0 + t * (255.0 - 178.0)) as u8
        } else {
            255
        };
        self.global_pwm = pwm;
        for zone in &mut self.zones {
            zone.fan_pwm = pwm;
        }
        pwm
    }

    pub fn check_throttling(&mut self) -> ThrottleAction {
        let mut max_temp = self.ambient_c;
        for zone in &self.zones {
            if zone.temp_c > max_temp {
                max_temp = zone.temp_c;
            }
        }
        if max_temp >= self.trip.critical {
            self.throttling_active = true;
            ThrottleAction::EmergencyShutdown
        } else if max_temp >= self.trip.hot {
            self.throttling_active = true;
            ThrottleAction::PowerGate
        } else if max_temp >= self.trip.warm {
            self.throttling_active = true;
            ThrottleAction::ReduceClock
        } else {
            self.throttling_active = false;
            ThrottleAction::None
        }
    }
}
