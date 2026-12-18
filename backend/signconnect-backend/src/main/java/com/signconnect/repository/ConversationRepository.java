
package com.signconnect.repository;

import java.util.List;
import java.util.Optional;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.Conversation;

public interface ConversationRepository
        extends JpaRepository<Conversation, Long> {

    List<Conversation> findAllByUserIdOrderByStartedAtDesc(Long userId);

    Optional<Conversation> findByConversationIdAndUserId(
            Long conversationId,
            Long userId
    );

    Optional<Conversation> findByConversationIdAndUserIdAndEndedAtIsNull(
            Long conversationId,
            Long userId
    );
}
