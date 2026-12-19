//! Wall-clock (`real`) and process CPU (`user`, `sys`) query timing.

use std::fmt;
use std::str::FromStr;
use std::time::{Duration, Instant};

use crate::error::CliError;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimerMode {
    #[default]
    Off,
    On,
}

impl FromStr for TimerMode {
    type Err = CliError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            _ => Err(CliError::Recoverable(format!(
                "invalid timer mode '{s}' (expected on or off)"
            ))),
        }
    }
}

impl fmt::Display for TimerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::On => f.write_str("on"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CpuTime {
    user: Duration,
    sys: Duration,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FullTiming {
    real: Duration,
    cpu: Option<CpuTime>,
}

impl fmt::Display for FullTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.cpu {
            Some(cpu) => write!(
                f,
                "Run Time (s): real {:.3} user {:.3} sys {:.3}",
                self.real.as_secs_f64(),
                cpu.user.as_secs_f64(),
                cpu.sys.as_secs_f64(),
            ),
            None => write!(f, "Run Time (s): real {:.3}", self.real.as_secs_f64()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum QueryTiming {
    None,
    Wall(Duration),
    Full(FullTiming),
}

pub(crate) struct QueryTimer(TimerState);

enum TimerState {
    Off,
    Wall(Instant),
    Full {
        start_real: Instant,
        start_cpu: Option<CpuTime>,
    },
}

impl QueryTimer {
    pub(crate) fn start(mode: TimerMode, need_wall: bool) -> Self {
        Self(match (mode, need_wall) {
            (TimerMode::On, _) => TimerState::Full {
                start_real: Instant::now(),
                start_cpu: read_cpu_time(),
            },
            (TimerMode::Off, true) => TimerState::Wall(Instant::now()),
            (TimerMode::Off, false) => TimerState::Off,
        })
    }

    pub(crate) fn elapsed(&self) -> QueryTiming {
        match self.0 {
            TimerState::Off => QueryTiming::None,
            TimerState::Wall(start) => QueryTiming::Wall(start.elapsed()),
            TimerState::Full {
                start_real,
                start_cpu,
            } => {
                let real = start_real.elapsed();
                let cpu = start_cpu.zip(read_cpu_time()).map(|(start, end)| CpuTime {
                    user: end.user.saturating_sub(start.user),
                    sys: end.sys.saturating_sub(start.sys),
                });
                QueryTiming::Full(FullTiming { real, cpu })
            }
        }
    }
}

#[cfg(unix)]
fn read_cpu_time() -> Option<CpuTime> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` initializes `usage` when it returns 0.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `rc == 0` guarantees `usage` was initialized by `getrusage`.
    let usage = unsafe { usage.assume_init() };
    Some(CpuTime {
        user: timeval_to_duration(usage.ru_utime)?,
        sys: timeval_to_duration(usage.ru_stime)?,
    })
}

#[cfg(unix)]
fn timeval_to_duration(tv: libc::timeval) -> Option<Duration> {
    let secs = u64::try_from(tv.tv_sec).ok()?;
    let micros = u64::try_from(tv.tv_usec).ok()?;
    Duration::from_secs(secs).checked_add(Duration::from_micros(micros))
}

#[cfg(not(unix))]
fn read_cpu_time() -> Option<CpuTime> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_formats_timer_mode() {
        assert_eq!("on".parse::<TimerMode>().unwrap(), TimerMode::On);
        assert_eq!("OFF".parse::<TimerMode>().unwrap(), TimerMode::Off);
        assert!("maybe".parse::<TimerMode>().is_err());
        assert_eq!(TimerMode::On.to_string(), "on");
        assert_eq!(TimerMode::Off.to_string(), "off");
    }

    #[test]
    fn formats_full_timing_with_and_without_cpu() {
        let with_cpu = FullTiming {
            real: Duration::from_millis(125),
            cpu: Some(CpuTime {
                user: Duration::from_millis(340),
                sys: Duration::from_millis(12),
            }),
        };
        assert_eq!(
            with_cpu.to_string(),
            "Run Time (s): real 0.125 user 0.340 sys 0.012"
        );

        let wall_only = FullTiming {
            real: Duration::from_millis(50),
            cpu: None,
        };
        assert_eq!(wall_only.to_string(), "Run Time (s): real 0.050");
    }

    #[test]
    fn query_timer_matches_requested_mode() {
        assert!(matches!(
            QueryTimer::start(TimerMode::Off, false).elapsed(),
            QueryTiming::None
        ));
        assert!(matches!(
            QueryTimer::start(TimerMode::Off, true).elapsed(),
            QueryTiming::Wall(_)
        ));
        let full = QueryTimer::start(TimerMode::On, false).elapsed();
        let QueryTiming::Full(timing) = full else {
            panic!("expected QueryTiming::Full");
        };
        #[cfg(unix)]
        assert!(timing.cpu.is_some());
        assert!(timing.to_string().starts_with("Run Time (s): real "));
    }

    #[cfg(unix)]
    #[test]
    fn timeval_to_duration_rejects_negative_fields() {
        let neg_sec = libc::timeval {
            tv_sec: -1,
            tv_usec: 0,
        };
        assert!(timeval_to_duration(neg_sec).is_none());

        let neg_usec = libc::timeval {
            tv_sec: 1,
            tv_usec: -5,
        };
        assert!(timeval_to_duration(neg_usec).is_none());
    }
}
