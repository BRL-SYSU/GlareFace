from dataloader.ffhq_blind_dataset import FFHQBlindDataset


def build_dataset(opt_path='dataloader/ffhq_blind_dataset.yml'):
    train_set = FFHQBlindDataset(is_training=True, opt_path=opt_path)
    val_set = FFHQBlindDataset(is_training=False, opt_path=opt_path)
    print(f'[Dataset] {len(train_set)=}, {len(val_set)=}')
    return train_set, val_set
