#import <UIKit/UIKit.h>
#import <TargetConditionals.h>
#import "Inkling.h"
#ifdef ATOMIC_QWEN4_CHAT
#import <os/proc.h>
#endif

static UILabel *label(UIFontTextStyle style, UIColor *color) {
    UILabel *view = [UILabel new];
    view.font = [UIFont preferredFontForTextStyle:style];
    view.adjustsFontForContentSizeCategory = YES;
    view.textColor = color;
    view.numberOfLines = 0;
    return view;
}

@interface ChatController : UIViewController <UITextViewDelegate>
@end

@implementation ChatController {
    UITextView *_input, *_answer;
    UIButton *_send;
    UILabel *_status, *_metrics;
    Inkling *_engine;
    dispatch_queue_t _worker;
    BOOL _ready, _busy;
#ifdef ATOMIC_QWEN4_CHAT
    BOOL _measuringSmoke, _repeatSmoke;
#endif
}

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.systemBackgroundColor;
#ifdef ATOMIC_QWEN4_CHAT
    self.title = @"Qwen4";
    NSString *name = @"Qwen4 35B-A3B";
    NSString *filename = @"Qwen4-35B-A3B-AD-IQ2_XS.gguf";
#else
    self.title = @"Inkling";
    NSString *name = @"Inkling IQ2_M";
    NSString *filename = @"Inkling-2-Mini-AD-IQ2_M.gguf";
#endif
    _engine = [Inkling new];
    _worker = dispatch_queue_create("inkling.inference", DISPATCH_QUEUE_SERIAL);
    _status = label(UIFontTextStyleSubheadline, UIColor.secondaryLabelColor);
    _status.text = [NSString stringWithFormat:@"Loading %@…", name];
    _answer = [UITextView new];
    _answer.editable = NO;
    _answer.accessibilityLabel = @"Reply";
    _answer.accessibilityIdentifier = @"answer";
    _answer.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _answer.adjustsFontForContentSizeCategory = YES;
    _answer.textContainerInset = UIEdgeInsetsZero;
    _answer.textContainer.lineFragmentPadding = 0;
    _metrics = label(UIFontTextStyleFootnote, UIColor.secondaryLabelColor);
    _metrics.accessibilityIdentifier = @"metrics";

    UILabel *inputLabel = label(UIFontTextStyleHeadline, UIColor.labelColor);
    inputLabel.text = @"Your question";
    _input = [UITextView new];
    _input.accessibilityLabel = inputLabel.text;
    _input.accessibilityIdentifier = @"prompt";
    _input.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _input.adjustsFontForContentSizeCategory = YES;
    _input.backgroundColor = UIColor.secondarySystemBackgroundColor;
    _input.layer.cornerRadius = 12;
    _input.textContainerInset = UIEdgeInsetsMake(10, 8, 10, 8);
    _input.delegate = self;
    _send = [UIButton buttonWithType:UIButtonTypeSystem];
    UIButtonConfiguration *config = UIButtonConfiguration.filledButtonConfiguration;
    config.title = @"Send";
    config.cornerStyle = UIButtonConfigurationCornerStyleMedium;
    _send.configuration = config;
    _send.accessibilityIdentifier = @"send";
    [_send addTarget:self action:@selector(sendQuestion) forControlEvents:UIControlEventTouchUpInside];
    [self refreshButton];

    UIStackView *stack = [[UIStackView alloc] initWithArrangedSubviews:@[_status, _answer, _metrics, inputLabel, _input, _send]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.spacing = 10;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:stack];
    UILayoutGuide *safe = self.view.safeAreaLayoutGuide;
    NSLayoutConstraint *inputHeight = [_input.heightAnchor constraintEqualToConstant:76];
    inputHeight.priority = UILayoutPriorityDefaultHigh;
    [NSLayoutConstraint activateConstraints:@[
        [stack.topAnchor constraintEqualToAnchor:safe.topAnchor constant:12],
        [stack.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:20],
        [stack.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-20],
        [stack.bottomAnchor constraintEqualToAnchor:self.view.keyboardLayoutGuide.topAnchor constant:-12],
        inputHeight, [_send.heightAnchor constraintGreaterThanOrEqualToConstant:44]
    ]];
    [_answer setContentHuggingPriority:UILayoutPriorityDefaultLow - 1 forAxis:UILayoutConstraintAxisVertical];
    dispatch_async(_worker, ^{
        NSString *dir = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        NSString *error = [self->_engine loadFromPath:[dir stringByAppendingPathComponent:filename]];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_ready = !error;
            self->_status.text = error ?: [name stringByAppendingString:@" · Ready"];
            [self refreshButton];
#ifdef ATOMIC_QWEN4_CHAT
            NSString *prompt = [NSUserDefaults.standardUserDefaults stringForKey:@"SmokePrompt"];
            if (prompt.length) {
                NSLog(@"Qwen4 load %@ available=%zu", self->_status.text, os_proc_available_memory());
                self->_measuringSmoke = self->_ready;
                self->_repeatSmoke = [NSUserDefaults.standardUserDefaults boolForKey:@"QwenRepeatPrompt"];
                self->_input.text = prompt;
                [self refreshButton];
                [self sendQuestion];
            }
#endif
        });
    });
}

- (NSString *)question {
    return [_input.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

- (void)refreshButton {
    _send.enabled = _ready && !_busy && self.question.length > 0;
}

- (void)textViewDidChange:(UITextView *)textView {
    [self refreshButton];
}

- (void)sendQuestion {
    if (!_send.enabled) return;
    NSTimeInterval start = NSProcessInfo.processInfo.systemUptime;
    NSString *question = self.question;
    _busy = YES;
    [self refreshButton];
    [_input resignFirstResponder];
    _answer.text = @"";
    _metrics.text = @"";
    _status.text = @"Generating…";
#ifdef ATOMIC_QWEN4_CHAT
    const BOOL smoke = _measuringSmoke;
    const BOOL idleDisabled = UIApplication.sharedApplication.idleTimerDisabled;
    if (smoke) UIApplication.sharedApplication.idleTimerDisabled = YES;
    __block unsigned updates = 0;
#endif
    dispatch_async(_worker, ^{
        NSString *status = [self->_engine replyTo:question since:start update:^(NSString *text, NSString *metrics) {
#ifdef ATOMIC_QWEN4_CHAT
            if (smoke && updates++ % 16 == 0) {
                NSLog(@"Qwen4 progress %@ available=%zu", metrics, os_proc_available_memory());
            }
#endif
            dispatch_async(dispatch_get_main_queue(), ^{
                self->_answer.text = text;
                if (text.length) [self->_answer scrollRangeToVisible:NSMakeRange(text.length - 1, 1)];
                self->_metrics.text = metrics;
            });
        }];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_status.text = status ?: @"Reply complete";
#ifdef ATOMIC_QWEN4_CHAT
            if (smoke) {
                self->_measuringSmoke = NO;
                UIApplication.sharedApplication.idleTimerDisabled = idleDisabled;
                NSLog(@"Qwen4 result %@ | %@ | %@", self->_status.text, self->_answer.text, self->_metrics.text);
            }
#endif
            self->_busy = NO;
            [self refreshButton];
#ifdef ATOMIC_QWEN4_CHAT
            // Repeat only the supplied test input. Never submit an edited question.
            if (smoke && self->_repeatSmoke && !status && [question isEqualToString:self.question]) {
                self->_repeatSmoke = NO;
                self->_measuringSmoke = YES;
                [self sendQuestion];
            }
#endif
        });
    });
}
@end

@interface ChatScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end
@implementation ChatScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [[UINavigationController alloc] initWithRootViewController:[ChatController new]];
    [self.window makeKeyAndVisible];
}
@end

@interface ChatApp : UIResponder <UIApplicationDelegate>
@end
@implementation ChatApp
@end

int main(int argc, char **argv) {
#ifdef ATOMIC_QWEN4_CHAT
    setenv("LLAMA_QWEN4_STREAM_TOKEN_ROWS", "1", 0);
#endif
#if TARGET_OS_SIMULATOR
#ifdef ATOMIC_QWEN4_CHAT
    // MTLSimDevice can crash when async readback wraps a host pointer.
    setenv("GGML_METAL_SIM_SYNC_READBACK", "1", 0);
    setenv("LLAMA_QWEN4_IOS_SIMULATOR", "1", 0);
#endif
    setenv("GGML_METAL_SHARED_BUFFERS_ENABLE", "1", 0);
    setenv("GGML_METAL_NO_RESIDENCY", "1", 0);
    setenv("GGML_METAL_FUSION_DISABLE", "1", 0);
    setenv("GGML_METAL_CONCURRENCY_DISABLE", "1", 0);
#endif
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([ChatApp class]));
    }
}
