# Writes data/team_ages.csv: mean squad age per team and Euro (same steps as newdata_age.txt).
# Used by winner_model.ipynb to estimate the optimal age A0 inside each training fold (no leakage).
library(dplyr)
library(stringr)
library(readr)

players <- read_csv(paste0("https://raw.githubusercontent.com/",
                           "guyabel/chord-uefa-ec/master/data/wiki_players.csv"))
team_age <- players %>%
  mutate(Age = as.numeric(str_extract(date_of_birth_age, "(?<=aged )\\d+"))) %>%
  filter(year >= 2004, year <= 2024) %>%
  group_by(year, squad) %>%
  summarise(AverageAge = mean(Age, na.rm = TRUE), .groups = "drop") %>%
  mutate(squad = ifelse(squad == "Republic of Ireland", "Ireland", squad)) %>%
  rename(Year = year, Team = squad)
write_csv(team_age, "data/team_ages.csv")
