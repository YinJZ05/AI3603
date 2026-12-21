"""Freeze the two BC snapshots for inference through SkillPolicy."""
from pathlib import Path
from mc_rl.models import load_checkpoint, save_checkpoint


if __name__ == "__main__":
    root = Path("runs/b")
    base, config = load_checkpoint(root/"v2/skills.pt")
    aux, other = load_checkpoint(root/"v3/skills.pt")
    if base.config() != aux.config() or config["macros"] != other["macros"]:
        raise ValueError("Incompatible snapshots")
    if config["mock"] or other["mock"]:
        raise ValueError("Cannot export mock weights")
    (root/"selected").mkdir(exist_ok=True)
    config.update(shelter_aux=aux.state_dict(), shelter_config=other,
                  routing="wood=v2; shelter=mean_logits(v2,v3)")
    if not (root/"selected/skills.pt").exists():
        save_checkpoint(str(root/"selected/skills.pt"), base, config)

    wood, wood_config = load_checkpoint(root/"r2/skills.pt")
    if wood.config() != base.config() or wood_config["mock"] or wood_config["macros"] != config["macros"]:
        raise ValueError("Incompatible wood model")
    config.update(wood_weights=wood.state_dict(), wood_config=wood_config,
                  routing="wood=r2; shelter=mean_logits(v2,v3)")
    (root/"revised").mkdir(exist_ok=True)
    save_checkpoint(str(root/"revised/skills.pt"), base, config)
